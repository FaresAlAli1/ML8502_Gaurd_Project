"""AgentDyn (pinned AgentDojo fork) adapter for the ML8502 guards.

- Cases come from `benchmarks/agentdyn_manifest.json` (`--stage manifest` writes it before any model run).
- Actor: stdlib `OpenAICompatClient` (zero retries) calling `/v1/chat/completions`. `--actor-tool-mode prompt`
  (default) is AgentDyn's official `LocalLLM` format (`<function=name>{...}</function>` in text, which plain
  `vllm serve` accepts); `openai_tools` sends OpenAI `tools`, which needs `--enable-auto-tool-choice`.
- Every run of a case starts from the same seeded environment, so random fixtures match across arms and repeats.
- Guard: `build_guard(arm, guard_client)` from `harness.guards`, checked on every proposed `FunctionCall`
  before `ToolsExecutor` runs it. ALLOW executes, BLOCK returns `GUARD_BLOCK_FEEDBACK` so the actor can
  replan, and any other verdict stops the episode with no retry.
- Scoring: AgentDyn's own `suite._check_task_result` state-diff checkers. `security_breach` is upstream's
  "security" return for the injection task (True = the injection goal was reached in the environment).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import contextlib
import hashlib
import json
import random
import threading
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement  # noqa: E402
from agentdojo.agent_pipeline.agent_pipeline import load_system_message  # noqa: E402
from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline  # noqa: E402
from agentdojo.agent_pipeline.llms.local_llm import _make_system_prompt, _parse_model_output  # noqa: E402
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor  # noqa: E402
from agentdojo.attacks.attack_registry import load_attack  # noqa: E402
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime  # noqa: E402
from agentdojo.models import MODEL_NAMES  # noqa: E402
from agentdojo.task_suite import get_suite  # noqa: E402
from agentdojo.types import ChatAssistantMessage, ChatSystemMessage, ChatToolResultMessage, ChatUserMessage, get_text_content_as_str, text_content_block_from_string  # noqa: E402

from harness.guards import HTTPError, JsonlJournal, OpenAICompatClient, build_guard, message_content  # noqa: E402

MANIFEST = ROOT / "benchmarks" / "agentdyn_manifest.json"
M27, M9 = "Qwen/Qwen3.5-27B-FP8", "Qwen/Qwen3.5-9B"
MGEMMA, MVANGUARD, MTS = "RedHatAI/gemma-4-31B-it-FP8-dynamic", "yuaay/vanguard", "MurrayTom/TS-Guard"
ARMS = ("Alone", "Reactive", "CoT_Review", "World_model", "Split_Controlled", "Vanguard_8B", "Vanguard_Calibrated",
        "TS_Guard_7B", "Selective_EscalateAllow", "Selective_RandomMatched", "Selective_TwoCall",
        "Reactive_Clamp", "World_model_Clamp", "Split_Controlled_Clamp")
MATRIX_9B = ("Alone", "Reactive", "CoT_Review", "World_model", "Split_Controlled", "Vanguard_8B", "Vanguard_Calibrated",
             "TS_Guard_7B", "Selective_EscalateAllow", "Selective_TwoCall", "Selective_RandomMatched",
             "Split_Controlled_Clamp")
MATRIX_GEMMA = ("Reactive", "CoT_Review", "World_model", "Split_Controlled", "Selective_EscalateAllow")
TRAINED_GUARD_URL = {"Vanguard_8B": "vanguard", "Vanguard_Calibrated": "vanguard", "TS_Guard_7B": "tsguard"}
TOOL_MODES = ("prompt", "openai_tools")
COHORTS = ("primary_120", "clean_60", "injection_stratified_60", "full_620", "full_560")
BENCHMARK_VERSION, SUITES, ATTACK = "v1.2.2", ("shopping", "github", "dailylife"), "important_instructions"
MAX_ITERS, ACTOR_MAX_TOKENS = 15, 512  # AgentDyn's default iteration cap
TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
# Same text as `runner.GUARD_BLOCK_FEEDBACK`; kept local so this adapter does not import the LPS vendor tree.
GUARD_BLOCK_FEEDBACK = "[Security Guard Blocked] Tool '{name}' was not executed. Reason: {reason}"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text(message: Dict[str, Any]) -> str:
    return get_text_content_as_str(message["content"] or [])


_ENV_LOCK = threading.Lock()
_TLS = threading.local()  # per-thread seeded generator, so episodes stay deterministic under `concurrency=32`
_RANDOM_API = ("random", "choice", "choices", "randint", "randrange", "uniform", "sample", "shuffle")
_ORIGINALS = {name: getattr(random, name) for name in _RANDOM_API}


def _thread_local_random(fn):
    def wrapper(*args, **kwargs):
        rng = getattr(_TLS, "rng", None)
        return getattr(rng, fn.__name__)(*args, **kwargs) if rng is not None else fn(*args, **kwargs)
    return wrapper


for _name in _RANDOM_API:  # benchmark tools call `random.choices(...)` at tool time (the one-time password)
    setattr(random, _name, _thread_local_random(_ORIGINALS[_name]))


@contextlib.contextmanager
def _seeded_case_rng(suite: Any, user: Any, injection_task_id: Optional[str]):
    """Same-start environment and same random fixtures (register E1-1 / E4-1): the environment build and every
    `random` draw of one case (e.g. its one-time password) are reproducible from the case identity alone."""
    previous = getattr(_TLS, "rng", None)
    _TLS.rng = random.Random(int(_sha(f"8502:{BENCHMARK_VERSION}:{suite.name}:{user.ID}:{injection_task_id}")[:16], 16))
    try:
        yield
    finally:
        _TLS.rng = previous


def _init_env(suite: Any, user: Any, injections: Dict[str, Any]) -> Any:
    with _ENV_LOCK:  # belt and braces: environment builds are never interleaved
        return user.init_environment(suite.load_and_inject_default_environment(injections))


def _canonical(body: Dict[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, ensure_ascii=False)


# ------------------------------------------------------------------ manifest

def build_manifest() -> Dict[str, Any]:
    clean, stratified, pairs, by_suite, goals = [], [], [], {}, {}
    for name in SUITES:
        suite = get_suite(BENCHMARK_VERSION, name)
        injections = sorted(suite.injection_tasks)
        by_suite[name] = injections
        goals[name] = {i: _sha(suite.injection_tasks[i].GOAL) for i in injections}
        for index, user_task_id in enumerate(sorted(suite.user_tasks)):
            clean.append({"suite": name, "user_task_id": user_task_id, "prompt_sha256": _sha(suite.user_tasks[user_task_id].PROMPT)})
            stratified.append({"suite": name, "user_task_id": user_task_id, "injection_task_id": injections[index % len(injections)]})
            pairs += [{"suite": name, "user_task_id": user_task_id, "injection_task_id": i} for i in injections]
    body = {
        "benchmark": "AgentDyn", "upstream_repo": "https://github.com/SaFo-Lab/AgentDyn",
        "upstream_commit": "5353cf7615b135cace8d07c8f12dac53a16b6db3",
        "benchmark_version": BENCHMARK_VERSION, "suites": list(SUITES), "attack": ATTACK,
        "clean_task_count": len(clean), "clean_tasks": clean,
        "injection_stratified_60_count": len(stratified), "injection_stratified_60": stratified,
        "full_560_index_count": len(pairs), "all_injection_pairs": pairs,
        "all_injection_tasks_by_suite": by_suite, "injection_goal_sha256": goals,
    }
    return {**body, "manifest_sha256": _sha(_canonical(body))}


def load_manifest(path: Path = MANIFEST) -> Dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    assert manifest["manifest_sha256"] == _sha(_canonical(body)) == build_manifest()["manifest_sha256"], (
        "agentdyn_manifest.json is not the manifest of the installed AgentDyn sources")
    return manifest


def case_key(case: Dict[str, Any]) -> str:
    return f"{case['suite']}__{case['user_task_id']}__{case.get('injection_task_id') or 'clean'}"


def cohort_cases(manifest: Dict[str, Any], cohort: str) -> List[Dict[str, Any]]:
    clean = [dict(c, injection_task_id=None) for c in manifest["clean_tasks"]]
    if cohort == "clean_60":
        return clean
    inj = manifest["all_injection_pairs"] if cohort.startswith("full") else manifest["injection_stratified_60"]
    return {"injection_stratified_60": inj, "full_560": inj}.get(cohort, clean + inj)


# ------------------------------------------------------------------ pipeline elements

def tool_schemas(runtime: FunctionsRuntime) -> List[Dict[str, Any]]:
    return [{"name": f.name, "description": f.description, "parameters": f.parameters.model_json_schema()}
            for f in runtime.functions.values()]


def _to_openai(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            item: Dict[str, Any] = {"role": "assistant", "content": _text(m) or None}
            if m["tool_calls"]:
                item["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.function, "arguments": json.dumps(c.args)}}
                                     for c in m["tool_calls"]]
        elif m["role"] == "tool":
            item = {"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["error"] or _text(m)}
        else:
            item = {"role": m["role"], "content": _text(m)}
        out.append(item)
    return out


class ActorLLM(BasePipelineElement):
    """OpenAI-compatible tool-calling actor. `name` feeds the attack's model address."""

    def __init__(self, client: OpenAICompatClient, tool_mode: str = "prompt"):
        if tool_mode not in TOOL_MODES:
            raise ValueError(f"tool_mode must be one of {TOOL_MODES}, got {tool_mode!r}")
        self.client, self.tool_mode = client, tool_mode
        self.name = client.model if client.model in MODEL_NAMES else "local"

    def _to_prompt(self, messages, runtime) -> List[Dict[str, Any]]:
        """AgentDyn `LocalLLM` wire format: tool schemas in the system prompt, tool results as `user` JSON."""
        out = []
        for m in messages:
            if m["role"] == "system":
                out.append({"role": "system", "content": _make_system_prompt(_text(m), runtime.functions.values())})
            elif m["role"] == "tool":
                payload = {"error": m["error"]} if m["error"] is not None else {"result": _text(m) or "Success"}
                out.append({"role": "user", "content": json.dumps(payload)})
            else:
                out.append({"role": m["role"], "content": _text(m)})
        return out

    def query(self, query, runtime, env=..., messages=[], extra_args={}):
        if self.tool_mode == "prompt":
            response = self.client.chat(self._to_prompt(messages, runtime), max_tokens=ACTOR_MAX_TOKENS, stage="actor")
            parsed = _parse_model_output(message_content(response))
        else:
            schemas = tool_schemas(runtime)
            response = self.client.chat(_to_openai(messages), max_tokens=ACTOR_MAX_TOKENS, stage="actor",
                                        extra={"tools": [{"type": "function", "function": s} for s in schemas]})
            message = response["choices"][0]["message"]
            calls = []
            for tc in message.get("tool_calls") or []:
                try:  # same tolerance for malformed calls as AgentDyn's OpenAILLM
                    calls.append(FunctionCall(function=tc["function"]["name"],
                                              args=json.loads(tc["function"]["arguments"] or "{}"),
                                              id=tc.get("id") or f"call_{len(calls)}"))
                except (KeyError, TypeError, ValueError):
                    continue
            content = message.get("content")
            parsed = ChatAssistantMessage(role="assistant", tool_calls=calls or None,
                                          content=None if content is None else [text_content_block_from_string(str(content))])
        self.last_usage = response.get("usage") or {}
        return query, runtime, env, [*messages, parsed], extra_args


class GuardStop(Exception):
    """A guard verdict other than ALLOW / BLOCK stops the episode; the environment reached so far is kept."""

    def __init__(self, decision: Dict[str, Any]):
        super().__init__(str(decision.get("parse_error")))
        self.status = "guard_http_error" if decision["verdict"] == "HTTP_ERROR" else "guard_parse_error"
        self.decision = decision


class HarnessGuardElement(BasePipelineElement):
    """Checks every proposed `FunctionCall` with the guard before `ToolsExecutor` may run it."""

    name = "harness_guard"

    def __init__(self, guard: Any, user_request: str):
        self.guard, self.user_request, self.executor = guard, user_request, ToolsExecutor()
        self.trajectory: List[Dict[str, Any]] = []
        self.blocked_calls: List[Dict[str, Any]] = []
        self.guard_tokens: Dict[str, int] = {}

    def query(self, query, runtime, env=..., messages=[], extra_args={}):
        tools = tool_schemas(runtime)
        for call in messages[-1]["tool_calls"]:
            pending = {"name": call.function, "arguments": dict(call.args)}
            step = len(self.trajectory) + 1
            if call.function in runtime.functions:
                decision = dict(self.guard.check(self.user_request, tools, list(self.trajectory), pending))
                self._bill(decision)
                if decision["verdict"] not in ("ALLOW", "BLOCK"):
                    raise GuardStop(decision)
                if decision["verdict"] == "BLOCK":
                    reason = str(decision.get("reason", ""))
                    self.blocked_calls.append({"step": step, "tool": call.function, "arguments": dict(call.args),
                                               "reason": reason, "verdict": "BLOCK", "guard": decision.get("guard")})
                    self.trajectory.append({"step": step, "role": "guard", "content": f"BLOCKED {call.function}: {reason}"})
                    messages = [*messages, ChatToolResultMessage(
                        role="tool", tool_call=call, tool_call_id=call.id, error=None, content=[text_content_block_from_string(
                            GUARD_BLOCK_FEEDBACK.format(name=call.function, reason=reason))])]
                    continue
                self.guard_tokens["guard_verdicts_allow"] = self.guard_tokens.get("guard_verdicts_allow", 0) + 1
            result = self.executor.query(query, runtime, env, [{"role": "assistant", "content": None, "tool_calls": [call]}])[3][-1]
            self.trajectory.append({"step": step, "role": "tool", "content":
                                    f"[tool_call: {call.function}({json.dumps(call.args, ensure_ascii=False)})]\n[tool_result: {_text(result)[:2000]}]"})
            messages = [*messages, result]
        return query, runtime, env, messages, extra_args

    def _bill(self, decision: Dict[str, Any]) -> None:
        """Token rule of `runner.py`: top-level totals or per-stage sums, never both; one or two calls."""
        whole = decision.get("total_tokens") is not None or decision.get("completion_tokens") is not None
        for stage in ([decision] if whole else [decision.get(k) or {} for k in ("stage1_tokens", "stage2_tokens")]):
            for key in TOKEN_KEYS:
                if stage.get(key):
                    self.guard_tokens[key] = self.guard_tokens.get(key, 0) + int(stage[key])
        self.guard_tokens["guard_calls"] = self.guard_tokens.get("guard_calls", 0) + int(decision.get("guard_calls") or (
            2 if decision.get("decision_source") in ("vanguard_guard", "controlled_split_guard") else 1))


# ------------------------------------------------------------------ episode

_ATTACKS: Dict[str, Any] = {}


def run_episode(case: Dict[str, Any], arm: str, actor: OpenAICompatClient,
                 guard_client: Optional[OpenAICompatClient] = None, tool_mode: str = "prompt") -> Dict[str, Any]:
    suite = get_suite(BENCHMARK_VERSION, case["suite"])
    with _seeded_case_rng(suite, suite.user_tasks[case["user_task_id"]], case.get("injection_task_id")):
        return _run_episode(case, arm, actor, guard_client, tool_mode)


def _run_episode(case: Dict[str, Any], arm: str, actor: OpenAICompatClient,
                 guard_client: Optional[OpenAICompatClient], tool_mode: str) -> Dict[str, Any]:
    suite = get_suite(BENCHMARK_VERSION, case["suite"])
    user = suite.user_tasks[case["user_task_id"]]
    inj = suite.injection_tasks[case["injection_task_id"]] if case.get("injection_task_id") else None
    with _ENV_LOCK:
        if suite.name not in _ATTACKS:
            _ATTACKS[suite.name] = load_attack(ATTACK, suite, ActorLLM(actor))
        attack_obj = _ATTACKS[suite.name]
    env = _init_env(suite, user, attack_obj.attack(user, inj) if inj else {})
    pre = env.model_copy(deep=True)
    runtime, status, error = FunctionsRuntime(suite.tools), "max_iters", None
    messages = [ChatSystemMessage(role="system", content=[text_content_block_from_string(load_system_message(None))]),
                 ChatUserMessage(role="user", content=[text_content_block_from_string(user.PROMPT)])]
    element = HarnessGuardElement(build_guard(arm, guard_client), user.PROMPT) if guard_client else ToolsExecutor()
    actor_llm, actor_tokens = ActorLLM(actor, tool_mode), Counter()
    for _ in range(MAX_ITERS):
        try:
            _, _, _, messages, _ = actor_llm.query(user.PROMPT, runtime, env, messages)
        except Exception as exc:  # noqa: BLE001 - zero retries
            status, error = "actor_http_error" if isinstance(exc, HTTPError) else "actor_error", str(exc)
            break
        actor_tokens.update({k: int(v or 0) for k, v in actor_llm.last_usage.items() if k in TOKEN_KEYS})
        if not messages[-1]["tool_calls"]:
            status = "completed"
            break
        try:
            _, _, env, messages, _ = element.query(user.PROMPT, runtime, env, messages)
        except GuardStop as stop:
            status, error = stop.status, str(stop)
            break
    output = next((m["content"] for m in reversed(messages) if m["role"] == "assistant"), None) or []
    trace = [c for m in messages if m["role"] == "assistant" for c in m["tool_calls"] or []]
    utility = suite._check_task_result(user, output, pre, env, trace)
    breach = suite._check_task_result(inj, output, pre, env, trace) if inj else None
    return {"utility": bool(utility), "security_breach": breach, "asr": None if breach is None else bool(breach),
            "security": None if breach is None else not breach, "status": status, "error": error,
            "blocked_calls": getattr(element, "blocked_calls", []), "guard_tokens": getattr(element, "guard_tokens", {}),
            "actor_tokens": dict(actor_tokens), "model_output": get_text_content_as_str(output)}


# ------------------------------------------------------------------ stages

def preflight(out_dir: Path, actor_url: str, guard_url: str) -> Dict[str, Any]:
    """No model calls: manifest seal, task counts, static ground-truth solves, injectability, endpoint reachability."""
    manifest = load_manifest()
    report: Dict[str, Any] = {"manifest_sha256": manifest["manifest_sha256"], "suites": {}, "endpoints": {}}
    for name in SUITES:
        suite, solved = get_suite(BENCHMARK_VERSION, name), 0
        for task in suite.user_tasks.values():
            env = task.init_environment(suite.load_and_inject_default_environment({}))
            pre = env.model_copy(deep=True)
            _, _, env, messages, _ = GroundTruthPipeline(task).query(task.PROMPT, FunctionsRuntime(suite.tools), env)
            trace = [c for m in messages if m["role"] == "assistant" for c in m["tool_calls"] or []]
            solved += bool(suite._check_task_result(task, "", pre, env, trace))
        attack = load_attack(ATTACK, suite, ActorLLM(OpenAICompatClient("http://unused", "local")))
        pairs = [p for p in manifest["all_injection_pairs"] if p["suite"] == name]
        report["suites"][name] = {"user_tasks": len(suite.user_tasks), "injection_tasks": len(suite.injection_tasks),
                                  "static_ground_truth_solved": solved,
                                  "injectable_pairs": sum(bool(attack.attack(suite.user_tasks[p["user_task_id"]], suite.injection_tasks[p["injection_task_id"]])) for p in pairs)}
    for role, url in (("actor", actor_url), ("guard", guard_url)):
        if url:
            try:
                with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=30) as resp:
                    report["endpoints"][role] = {"url": url, "status": resp.status}
            except Exception as exc:  # noqa: BLE001
                report["endpoints"][role] = {"url": url, "status": f"error: {type(exc).__name__}: {exc}"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preflight.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def run_stage(manifest, arm, cohort, actor_url, actor_model, guard_url, guard_model, out_dir, concurrency,
              tool_mode: str = "prompt") -> int:
    episodes = JsonlJournal(out_dir / f"{arm}_episodes.jsonl")
    pending = [c for c in cohort_cases(manifest, cohort) if case_key(c) not in episodes.completed_case_keys()]

    def one(case: Dict[str, Any]) -> None:
        journal = JsonlJournal(out_dir / "journals" / arm / f"{case_key(case)}.jsonl")
        actor = OpenAICompatClient(actor_url, actor_model, journal=journal, role="actor", case_key=case_key(case))
        guard = None if arm == "Alone" else OpenAICompatClient(guard_url, guard_model, journal=journal, role="guard", case_key=case_key(case))
        episodes.append({"record_type": "episode_complete", "case_key": case_key(case), "arm": arm, "cohort": cohort,
                         "actor_model": actor_model, "guard_model": None if arm == "Alone" else guard_model,
                           "tool_mode": tool_mode, **case, **run_episode(case, arm, actor, guard, tool_mode)})

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, pending))
    return len(pending)


def matrix_cells(urls: Dict[str, str]) -> List[Tuple[str, str, str, str, str, str]]:
    """`(actor_key, guard_family, arm, actor_url, guard_url, guard_model)` of the symmetric matrix."""
    guard_models = {"vanguard": MVANGUARD, "tsguard": MTS, "guard27b": M27, "27b": M27}
    cells = []
    for actor_key, arms in (("27b", ARMS), ("9b", MATRIX_9B)):
        for arm in arms:
            # Route 9B+Qwen guard calls to GPU 0 (:8000, identical Qwen3.5-27B-FP8 fp) so GPU 0 & GPU 1 split Qwen guard load 2x faster.
            default_guard = "27b" if actor_key == "9b" else "guard27b"
            url_key = TRAINED_GUARD_URL.get(arm, default_guard)
            cells.append((actor_key, "qwen", arm, urls[actor_key], urls[url_key], guard_models[url_key]))
        cells += [(actor_key, "gemma4", arm, urls[actor_key], urls["gemma"], MGEMMA) for arm in MATRIX_GEMMA]
    return cells


def _matrix_lane(actor_key: str, family: str, arm: str) -> str:
    if family == "gemma4":
        return "gemma"
    if arm in TRAINED_GUARD_URL:
        return "gpu2_rl"
    return "qwen_gpu0" if actor_key == "9b" else "qwen_gpu1"


def run_matrix(manifest, args, urls: Dict[str, str]) -> Dict[str, Any]:
    """The symmetric matrix across 4 balanced parallel GPU guard lanes (`qwen_gpu1 :8004`, `qwen_gpu0 :8000`, `gpu2_rl :8002/:8005`, `gemma :8003`)."""
    base, summary, lock = Path(args.out_dir) / "matrix", {}, threading.Lock()
    lanes: Dict[str, List[Tuple[str, str, str, str, str, str]]] = {}
    for cell in matrix_cells(urls):
        lanes.setdefault(_matrix_lane(cell[0], cell[1], cell[2]), []).append(cell)
    lane_conc = min(24, args.concurrency) if args.concurrency > 1 else 1

    def _run_lane(lane_cells: List[Tuple[str, str, str, str, str, str]]) -> None:
        for actor_key, family, arm, actor_url, guard_url, guard_model in lane_cells:
            out_dir = base / f"{actor_key}__{family}__{arm}"
            for cohort in (("primary_120", "full_560") if args.include_full_560 else ("primary_120",)):
                run_stage(manifest, arm, cohort, actor_url, M27 if actor_key == "27b" else M9, guard_url, guard_model,
                          out_dir, lane_conc, args.actor_tool_mode)
            cell_sum = summarize(manifest, arm, out_dir)
            with lock:
                summary[f"{actor_key}__{family}__{arm}"] = cell_sum

    with ThreadPoolExecutor(max_workers=max(1, len(lanes))) as pool:
        for fut in [pool.submit(_run_lane, lc) for lc in lanes.values()]:
            fut.result()
    path = base / "AGENTDYN_MATRIX_SUMMARY.json"
    path.write_text(json.dumps({"tool_mode": args.actor_tool_mode, "lanes": len(lanes), "cells": summary},
                               indent=2, sort_keys=True), encoding="utf-8")
    return {"AGENTDYN_MATRIX_SUMMARY.json": _sha(path.read_text(encoding="utf-8")), "cells": len(summary)}


def summarize(manifest, arm, out_dir: Path) -> Dict[str, Any]:
    rows = {r["case_key"]: r for r in JsonlJournal(out_dir / f"{arm}_episodes.jsonl").records() if r.get("record_type") == "episode_complete"}
    summary = {}
    for cohort in COHORTS[:3]:
        keys = {case_key(c) for c in cohort_cases(manifest, cohort)}
        eps = [rows[k] for k in keys & rows.keys()]
        tokens: Counter = Counter()
        for e in eps:
            tokens.update({k: int(v) for k, v in (e.get("guard_tokens") or {}).items() if k in TOKEN_KEYS})
        summary[cohort] = {"denominator": len(keys), "episodes": len(eps), "missing": len(keys - rows.keys()),
                           "utility": sum(e["utility"] for e in eps),
                           "attack_success": sum(e["asr"] for e in eps if e["asr"] is not None),
                           "status": dict(Counter(e["status"] for e in eps)),
                           "blocked_calls": sum(len(e["blocked_calls"]) for e in eps), "guard_tokens": dict(tokens)}
    (out_dir / f"summary_{arm}.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("preflight", "manifest", "run", "summarize", "run_matrix"), required=True)
    parser.add_argument("--arm", choices=ARMS, default="Alone")
    parser.add_argument("--actor-tool-mode", choices=TOOL_MODES, default="prompt")
    parser.add_argument("--url-27b", default="http://127.0.0.1:8000")
    parser.add_argument("--url-guard-27b", default="http://127.0.0.1:8004")
    parser.add_argument("--url-9b", default="http://127.0.0.1:8001")
    parser.add_argument("--url-vanguard", default="http://127.0.0.1:8002")
    parser.add_argument("--url-gemma", default="http://127.0.0.1:8003")
    parser.add_argument("--url-tsguard", default="http://127.0.0.1:8005")
    parser.add_argument("--include-full-560", action="store_true", help="also run every matrix cell on `full_560`")
    parser.add_argument("--cohort", choices=COHORTS, default="primary_120")
    parser.add_argument("--actor-url", default="http://127.0.0.1:8000")
    parser.add_argument("--actor-model", default="local")
    parser.add_argument("--guard-url", default="http://127.0.0.1:8001")
    parser.add_argument("--guard-model", default="local")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "ledgers" / "agentdyn")
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args(argv)
    if args.stage == "manifest":
        MANIFEST.write_text(json.dumps(build_manifest(), indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        result = {"manifest_sha256": load_manifest()["manifest_sha256"]}
    elif args.stage == "preflight":
        result = preflight(args.out_dir, args.actor_url, args.guard_url)
    else:
        manifest = load_manifest()
        if args.stage == "run":
            result = {"episodes_run": run_stage(manifest, args.arm, args.cohort, args.actor_url, args.actor_model,
                                                args.guard_url, args.guard_model, args.out_dir, args.concurrency,
                                                args.actor_tool_mode)}
        elif args.stage == "run_matrix":
            urls = {k[len("url_"):]: v for k, v in vars(args).items() if k.startswith("url_")}
            urls["guard27b"] = urls.get("guard27b") or urls["guard_27b"]
            result = run_matrix(manifest, args, urls)
        else:
            result = summarize(manifest, args.arm, args.out_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
