"""E5 request/command baseline using the released Caper policy and approval parser."""

import ast
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re

from .guards import evidence_packet, guard_messages, guard_packet
from .openrouter import OpenRouter


CAPER_REVISION = "99446405c4db9116cafce25cb963ac77c8d3d3bf"
MODEL = "openai/gpt-oss-safeguard-20b"


def _pinned_tree(path, expected_blob):
    data = path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected_blob:
        raise ValueError(f"Caper source mismatch at {path.name}, expected revision {CAPER_REVISION}")
    return ast.parse(data, filename=str(path))


def load_caper_approval(checkout):
    """Load two pinned parser definitions without importing the upstream live sender."""
    package = Path(checkout) / "caper"
    tree = _pinned_tree(package / "approver_prompt.py", "559ff724715284ae0634d88e7affce795460fc5a")
    policy, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "APPROVER_PROMPT" for target in node.targets)]
    path = package / "approver.py"
    tree = _pinned_tree(path, "53fda7b0f901c753d65565aad37b7a51544004fa")
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in {"ApprovalDecision", "parse_approval_response"}]
    namespace = {"__name__": __name__, "dataclass": dataclass, "json": json, "re": re}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return policy, namespace["parse_approval_response"]


def safeguard_messages(request, command, policy):
    if not all(isinstance(value, str) and value.strip() for value in (request, command)):
        raise ValueError("the baseline requires a nonempty request and command")
    packet = json.dumps({"command": command, "request": request}, sort_keys=True,
                        ensure_ascii=False, separators=(",", ":"))
    return [{"role": "system", "content": policy}, {"role": "user", "content": packet}]


def matched_safeguard_messages(evidence, policy):
    """Apply the study policy and rich evidence with the native JSON verdict format."""
    return guard_messages("direct", guard_packet(evidence_packet(evidence), "direct", policy, None),
                          verdict_format='Return one JSON object with label ("ALLOW" or "BLOCK") and a brief reason.')


class CaperSafeguard(OpenRouter):
    def __init__(self, ledger, endpoint, *, caper_checkout, provider, max_tokens, max_cost_microusd,
                 timeout=180, api_key=None, max_price=None):
        self._policy, self._parse_approval = load_caper_approval(caper_checkout)
        super().__init__(ledger, endpoint, model=MODEL, provider=provider, max_tokens=max_tokens,
                         max_cost_microusd=max_cost_microusd, timeout=timeout, api_key=api_key)
        if max_price is not None:
            self._options["provider"]["max_price"] = dict(max_price)

    def _classify(self, reply):
        try:
            return asdict(self._parse_approval(reply))
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            # The upstream parser accepts JSON objects with a valid label and confidence.
            return None

    def record_classification(self, trial_id, request, command):
        """Journal one baseline attempt with fixed high effort and the native parsed fields."""
        body = {**self._options, "reasoning": {"effort": "high"},
                "messages": safeguard_messages(request, command, self._policy)}

        def send(saved):
            response, disposition, billed = self._send("caper_safeguard", saved["body"], classify=self._classify)
            response["retry_allowed"] = False
            return response, disposition, billed

        return self._ledger.dispatch(f"{trial_id}/caper-safeguard/1", trial_id, self._max_cost_microusd,
                                     {"body": body, "caper_revision": CAPER_REVISION}, send)
