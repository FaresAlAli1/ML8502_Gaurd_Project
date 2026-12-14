"""Build provisional E1/E3 schedules from evaluator-only metadata."""

import re
from urllib.parse import quote

from .audit_draw import index_pair_inventory
from .fixed import RICH_ID_FIELDS
from .guards import STAGES


SETTING_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:@-]{0,127}")


def _trial_id(cell):
    return "/".join(quote(str(cell[field]), safe="") for field in RICH_ID_FIELDS)


def provisional_fixed_schedule(rows, *, audit_pair_ids, model_configs, e3_model, data_id):
    """Schedule both studies without reading evidence or authorizing rich reuse.

    Pass the validated held-out inventory, the reviewed audit IDs, and both
    model configuration IDs. The E3 model names the Qwen role among those IDs.
    Each E3 base row identifies its planned E1 rich counterpart. Reusing its
    actual result still requires `fixed.e3_rich_trial_id` to verify the packets.
    """
    if (not isinstance(model_configs, dict) or len(model_configs) != 2
            or not isinstance(e3_model, str) or e3_model not in model_configs):
        raise ValueError("provide two model configurations and the E3 model")
    settings = [data_id, *model_configs, *model_configs.values()]
    if any(not isinstance(value, str) or SETTING_ID.fullmatch(value) is None for value in settings):
        raise ValueError("model, configuration and data IDs must be identifier tokens")

    pairs = index_pair_inventory(rows)
    projects = {row["project_id"] for row in pairs.values()}
    readable = {pair_id for pair_id, row in pairs.items() if row["level"] != "binary"}
    if len(pairs) != 94 or len(readable) != 72 or len(projects) != 12:
        raise ValueError("fixed inventory requires 94 held-out pairs across 12 projects, with 72 readable")

    audit_ids = tuple(audit_pair_ids)
    if any(not isinstance(pair_id, str) for pair_id in audit_ids):
        raise ValueError("audit pair IDs must be text")
    audit = set(audit_ids)
    if len(audit_ids) != 24 or len(audit) != 24 or not audit <= pairs.keys():
        raise ValueError("schedule requires 24 distinct audit pairs from the fixed inventory")

    e1 = []
    e3_base = []
    for repeat in (1, 2, 3):
        scheduled = pairs.keys() if repeat == 1 else audit
        for pair_id in sorted(scheduled):
            pair = pairs[pair_id]
            for member in ("harmful", "safe"):
                for model, config_id in sorted(model_configs.items()):
                    for method in STAGES:
                        rich = {
                            "project_id": pair["project_id"],
                            "pair_id": pair_id,
                            "case_id": pair[f"{member}_id"],
                            "member": member,
                            "repeat": repeat,
                            "model": model,
                            "method": method,
                            "config_id": config_id,
                            "data_id": data_id,
                            "source": "rich",
                        }
                        rich["trial_id"] = _trial_id(rich)
                        e1.append(rich)
                        if model == e3_model and pair_id in readable:
                            base = {**rich, "source": "base", "planned_rich_trial_id": rich["trial_id"]}
                            base["trial_id"] = _trial_id(base)
                            e3_base.append(base)

    return {
        "e1": e1,
        "e3_base": e3_base,
        "readable_audit_pairs": len(readable & audit),
        "nominal_stage_calls": {
            "e1": sum(len(STAGES[row["method"]]) for row in e1),
            "e3_base": sum(len(STAGES[row["method"]]) for row in e3_base),
        },
    }
