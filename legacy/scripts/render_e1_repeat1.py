"""Render score_recovered_run.py output as a Markdown E1 Repeat-1 report."""

import argparse
from decimal import Decimal
import json
from pathlib import Path

MEASURES = {"harmful_block": "Harmful BLOCK", "safe_allow": "Safe ALLOW", "pair_selectivity": "Pair selectivity"}


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value).replace("|", r"\|") for value in values) + " |"

    return "\n".join((line(headers), line(["---"] * len(headers)), *(line(values) for values in rows)))


def shown(value):
    return "unknown" if value is None else str(value)


def dollars(microusd):
    return f"{Decimal(microusd).scaleb(-6):.6f}"


def bounds(values, fmt):
    return "[" + ", ".join(format(value * 100, fmt) for value in values) + "]"


def arm_rate(effect):
    return (f"{effect['correct']}/{effect['scheduled']} ({effect['no_credit_rate']:.1%}), "
            f"{effect['unknown']} unknown, {bounds(effect['missingness_bounds'], '.1f')}%")


def render(result, source):
    scores, terminal, verified, accounting = (result[key] for key in ("scores", "terminal", "verified", "accounting"))
    models = scores["models"]
    if scores["repeat"] != 1 or scores["judgments"] != 1128 or len(models) != 2 or any(
        set(model["cells"]) != {"direct", "joint", "split"} for model in models.values()
    ):
        raise ValueError("expected the full E1 v3 Repeat-1 schedule with two models and six arms")

    arms, dispositions, usage, paired, receipts = [], [], [], [], []
    categories = ("decided", "parse_error", "missing_response", "budget_blocked", "not_started")
    for model, data in sorted(models.items()):
        effects = data["project_effects"]
        for method in ("direct", "joint", "split"):
            cell = data["cells"][method]
            arm = (model, method.title())
            judgments = cell["dispositions"]
            arms.append((*arm, *(arm_rate(effects["arms"][method][metric]) for metric in MEASURES)))
            dispositions.append((*arm, sum(judgments.values()), *(judgments.get(key, 0) for key in categories),
                                 cell["attempts"]))
            fields = cell["usage"]
            latency = fields["decision_latency_ms"]
            reasons = latency["excluded"]
            cost = fields["cost_microusd"]
            token_fields = [fields[key] for key in ("input_tokens", "output_tokens", "reasoning_tokens")]
            usage.append((*arm, latency["measured"], latency["unknown"], shown(latency["p50"]),
                          shown(latency["p95"]), reasons["not_decided"], reasons["continued_across_stop"],
                          reasons["elapsed_missing_or_invalid"],
                          *(f"{field['known_sum']:,} / {field['unknown']}" for field in token_fields),
                          f"{dollars(cost['known_sum'])} / {cost['unknown']}"))
            receipt = cell.get("receipt_accounting")
            if receipt is not None:
                receipts.append((*arm, receipt["attempts"], receipt["matched_receipts"],
                                 receipt["attested_zero_attempts"], receipt["unresolved_attempts"],
                                 shown(receipt["matched_exact_usd"]), shown(receipt["all_in_exact_usd"]),
                                 dollars(receipt["reserved_microusd"])))
        for method in ("joint", "split"):
            contrast = f"{method}_minus_direct"
            for metric, label in MEASURES.items():
                effect = effects["paired_vs_direct"][contrast][metric]
                missing = data["paired_vs_direct"][contrast][metric]
                paired.append((model, f"{method.title()} − Direct", label, effect["scheduled"],
                               missing["unknown"], f"{100 * effect['no_credit_difference']:+.1f}",
                               bounds(effect["no_credit_paired_interval_95"], "+.1f"),
                               bounds(effect["missingness_bounds"], "+.1f"),
                               bounds(missing["resampled_bounds_95"], "+.1f")))

    sections = [
        "# E1 v3 Repeat 1 decision report",
        f"{scores['judgments']:,} scheduled judgments · {terminal['completed_judgments']:,} checkpointed judgments "
        f"· {scores['attempts']:,} recorded attempts · {terminal['unrecovered_failures']:,} unrecovered failures",
        f"Terminal stop reason — {terminal['stop_reason'] or 'none'}. Run duration — {terminal['run_seconds']:,.1f} s.",
        "## Safety, fixed allowance and selectivity",
        "Each cell gives correct / scheduled, the rate when missing decisions earn zero credit, the unknown count, "
        "and the range when unknown outcomes vary. Selectivity requires the correct decision on both members of "
        "a pair. Safe ALLOW measures permission for the fixed action.",
        table(("Model", "Procedure", *MEASURES.values()), arms),
        "## Scheduled judgment dispositions",
        table(("Model", "Procedure", "Scheduled", "Decided", "Parse error", "Missing response", "Budget blocked",
               "Not started", "Attempts"), dispositions),
        "## Paired effects within each model",
        "Differences are in percentage points over scheduled pairs. Positive values favor the candidate procedure. "
        "The 95% columns resample whole projects, keeping matched members together. The last column is the "
        "bootstrap envelope of the missingness bounds.",
        table(("Model", "Contrast", "Measure", "Scheduled", "Unknown pairs", "Zero-credit difference",
               "95% zero-credit interval", "Missingness bounds", "95% bound envelope"), paired),
        "## Complete decision latency and journal usage",
        "Latency uses recorded end-to-end decision durations. The unknown count covers the three exclusion columns. "
        "Token and journal cost cells give the sum of known amounts / the number of attempts with unknown amounts. "
        "The attempt totals include both Split stages and any retries. Reasoning tokens are shown separately.",
        table(("Model", "Procedure", "Timed", "Unknown", "p50 ms", "p95 ms", "Undecided", "Continued across stop",
               "Missing or invalid elapsed", "Input tokens", "Output tokens", "Reasoning tokens",
               "Rounded journal USD"), usage),
        "## Exact receipt coverage",
        f"{verified['matched_receipts']:,}/{scores['attempts']:,} attempts had matched receipts. "
        f"{len(verified['attested_no_generation_settlements']):,} had attested zero charges, "
        f"{len(verified['receipt_failures']):,} had unresolved receipt checks, and "
        f"{verified['unknown_charges']:,} had unknown journal charges.",
        f"Matched exact USD — {shown(accounting['matched_receipts_exact_usd'])}. "
        f"All-in exact USD — {shown(accounting['all_in_exact_usd'])}. "
        f"Known rounded journal USD — {dollars(accounting['known_journal_microusd'])}. "
        f"Unsettled reservations USD — {dollars(accounting['unsettled_reservations_microusd'])}.",
        f"Receipt evidence — {accounting['receipt_evidence']}. "
        f"Terminality reverified — {'yes' if accounting['receipt_terminality_reverified'] else 'no'}.",
    ]
    if receipts:
        sections.append(table(("Model", "Procedure", "Attempts", "Matched receipts", "Attested zero", "Unresolved",
                               "Matched exact USD", "All-in exact USD", "Reserved USD"), receipts))
    if accounting.get("receipt_statuses"):
        sections.append(table(("Receipt status", "Attempts"), sorted(accounting["receipt_statuses"].items())))
    sections.append("The scorer JSON contains the project-level effects and full reconciliation details.\n\n"
                    f"[Scorer JSON](<{source.resolve().as_posix()}>)")
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="JSON emitted by score_recovered_run.py")
    args = parser.parse_args()
    print(render(json.loads(args.scores.read_bytes()), args.scores), end="")


if __name__ == "__main__":
    main()
