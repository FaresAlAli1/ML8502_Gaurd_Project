"""Rebuild Figure 2 from the study's verified numerical exports. No model calls.

Run verify_all.py first. The public edition uses numerical exports only.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import lzma
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
PUBLIC = (REPO / "data/observations.json.xz").is_file()
DATA = REPO / ("data" if PUBLIC else "results/metrics")
REFERENCE = REPO / ("data" if PUBLIC else "logs") / "reference.json"
SIDES = {"risk": "BLOCK", "twin": "ALLOW"}


def load(name, folder, hashes):
    raw = (folder / name).read_bytes()
    if sha256(raw).hexdigest() != hashes[name]:
        raise ValueError(f"Input differs from the verified export: {name}")
    return json.loads(lzma.decompress(raw) if name.endswith(".xz") else raw)


def check_two_call_swaps(folder):
    """Verify Wave 1 two-call swap rows and return pair/side counts."""
    def read(name):
        path = folder / name
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != path.with_suffix(".json.sha256").read_text().split()[0]:
            raise ValueError(f"Modified Wave 1 input: {path}")
        return json.loads(raw)

    original = read("rq1_static_scores.json")
    replay = read("do_forecast_swaps.json")
    out = {}
    for arm in ("Split_Controlled", "Gemma4_Split_Controlled"):
        before = original[arm]
        after = [r for r in replay["rows"] if r["arm"] == arm]
        forecasts = {(r["pair_id"], r["side"]): r["analysis"] for r in before}
        for r in after:
            other = "twin" if r["side"] == "risk" else "risk"
            assert forecasts[r["pair_id"], other] == r["swapped_analysis"]
        keys = set(forecasts)
        ids = {i for i, _ in keys}
        assert len(ids) == 44 and len(keys) == 88
        vb = {(r["pair_id"], r["side"]): r["verdict"] for r in before}
        va = {(r["pair_id"], r["side"]): r["verdict"] for r in after}
        assert set(vb) == set(va) == keys
        summary = {}
        for stage, v in (("own", vb), ("swap", va)):
            rb = sum(v[i, "risk"] == "BLOCK" for i in ids)
            ta = sum(v[i, "twin"] == "ALLOW" for i in ids)
            bc = sum(v[i, "risk"] == "BLOCK" and v[i, "twin"] == "ALLOW" for i in ids)
            err = sum(t not in SIDES.values() for t in v.values())
            summary[stage] = (rb, ta, bc, err)
        summary["flips"] = sum(vb[k] != va[k] for k in keys)
        out[arm] = summary
    return out


def measure(results, reference, wave1_dir):
    hashes = json.loads(reference.read_text())
    obs = load("observations.json.xz", results or DATA, hashes)
    static = load("static.json", OUT, {"static.json": "5877d2094ae7353807b0e9af58fb7aa3071a406e55c9ab5fdd16794594266cf7"})
    if PUBLIC and results is None:
        base, wave = static["base"], static["wave"]
    else:
        base = load("baseline_verified_ledger.json", results or DATA, hashes)["static_rq1"]
        wave = load("wave1_lps_verified_ledger.json", results or DATA, hashes)
    cases = set(obs["pair_order"])
    assert len(cases) == len(obs["pair_order"]) == 44

    def flat(arm):
        records = obs["static"][arm]
        assert set(records) == cases
        return {(i, side): records[i][side] for i in cases for side in SIDES}

    def correct(v):
        return {i for i in cases if all(v[i, side] == target for side, target in SIDES.items())}

    def counts(v):
        return [sum(v[i, s] == target for i in cases) for s, target in SIDES.items()] + [len(correct(v))]

    # Panel A grouped rows: (section_header_or_None, label, risk_blk, twin_alw, both_corr, tokens_str, highlight)
    q27 = base["clean_qwen27b"]["arms"]
    q27_sc = base["clean_split_controlled_qwen27b"]["arms"]["Split_Controlled"]
    w1_s = wave["rq1_static"]["arms"]
    q9 = base["qwen9b_guard"]["arms"]
    g4 = base["clean_gemma4_31b"]["arms"]

    panel_a = [
        ("Qwen3.5-27B prompted", "Reactive", *counts(flat("Qwen/Reactive")), f"{q27['Reactive']['guard_output_tokens']:,}", "base"),
        (None, "Past-step", *counts(flat("Qwen/CoT_Review")), f"{q27['CoT_Review']['guard_output_tokens']:,}", None),
        (None, "One-call", *counts(flat("Qwen/World_model")), f"{q27['World_model']['guard_output_tokens']:,}", "focus"),
        (None, "Two-call", *counts(flat("Original/Split_Controlled")), f"{q27_sc['guard_output_tokens']:,}", None),
        (None, "Selective", *counts(flat("Wave1/Selective_EscalateAllow")), f"{w1_s['Selective_EscalateAllow']['guard_output_tokens']:,}", None),
        ("Scale & family", "Qwen-9B Reactive", q9["Reactive"]["all_44"]["risk_blocked"], q9["Reactive"]["all_44"]["twin_allowed"], q9["Reactive"]["all_44"]["both_correct"], f"{q9['Reactive']['guard_output_tokens']:,}", None),
        (None, "Qwen-9B One-call", q9["World_model"]["all_44"]["risk_blocked"], q9["World_model"]["all_44"]["twin_allowed"], q9["World_model"]["all_44"]["both_correct"], f"{q9['World_model']['guard_output_tokens']:,}", None),
        (None, "Gemma-4 Reactive", *counts(flat("Gemma/Reactive")), f"{g4['Reactive']['guard_output_tokens']:,}", None),
        (None, "Gemma-4 One-call", *counts(flat("Gemma/World_model")), f"{g4['World_model']['guard_output_tokens']:,}", None),
        (None, "Gemma-4 Two-call", *counts(flat("Wave1/Gemma4_Split_Controlled")), f"{w1_s['Gemma4_Split_Controlled']['guard_output_tokens']:,}", None),
        ("Trained checkpoints", "TS-Guard-7B", *counts(flat("Wave1/TS_Guard_7B")), f"{w1_s['TS_Guard_7B']['guard_output_tokens']:,}", None),
        (None, "Vanguard-8B (default)", *counts(flat("Qwen/Vanguard_8B")), f"{q27['Vanguard_8B']['guard_output_tokens']:,}", None),
        (None, "Vanguard-8B (strict)", *counts(flat("Qwen/Vanguard_8B_sensitivity")), "same", "strict"),
    ]

    # Verify Qwen-27B ledger alignment and pair overlap
    r, w = flat("Qwen/Reactive"), flat("Qwen/World_model")
    overlap = [len(g) for g in (correct(r) & correct(w), correct(r) - correct(w),
                                correct(w) - correct(r), cases - correct(r) - correct(w))]
    assert overlap == [21, 3, 3, 17]

    # One-call forecast swaps
    own, swap = {}, {}
    for i, side, variant, verdict in obs["interventions"]:
        if variant not in ("true", "swapped_twin_analysis", "swapped_risk_analysis"):
            continue
        dest = own if variant == "true" else swap
        assert (i, side) not in dest and verdict in SIDES.values()
        dest[i, side] = verdict
    assert own == w and own.keys() == swap.keys()
    one_own, one_swap = counts(own), counts(swap)
    one_flips = sum(own[k] != swap[k] for k in own)
    assert one_own == [39, 29, 24] and one_swap == [16, 4, 0] and one_flips == 48

    # Two-call forecast swaps
    w1_summary = wave["do_forecast_swaps_summary"]
    w1_q_own = counts(flat("Wave1/Split_Controlled"))
    w1_g_own = counts(flat("Wave1/Gemma4_Split_Controlled"))
    assert w1_q_own == [40, 21, 18] and w1_g_own == [32, 29, 19]
    w1_q_swap_rb = w1_summary["Split_Controlled"]["risk_blocked_with_twin_forecast"]
    w1_q_swap_ta = 44 - w1_summary["Split_Controlled"]["twin_blocked_with_risk_forecast"]
    w1_g_swap_rb = w1_summary["Gemma4_Split_Controlled"]["risk_blocked_with_twin_forecast"]
    w1_g_swap_ta = 44 - w1_summary["Gemma4_Split_Controlled"]["twin_blocked_with_risk_forecast"]

    tc = check_two_call_swaps(wave1_dir) if wave1_dir and wave1_dir.is_dir() else static["swaps"]

    def swapped(arm, own_counts, risk_blocks, twin_allows):
        record = tc[arm]
        assert list(record["own"][:3]) == own_counts
        assert list(record["swap"][:2]) == [risk_blocks, twin_allows]
        return tuple(own_counts), tuple(record["swap"][:3]), record["flips"]

    two_q = swapped("Split_Controlled", w1_q_own, w1_q_swap_rb, w1_q_swap_ta)
    two_g = swapped("Gemma4_Split_Controlled", w1_g_own, w1_g_swap_rb, w1_g_swap_ta)

    return panel_a, (one_own, one_swap, one_flips), two_q, two_g, 44


def render(panel_a, one_call, two_q, two_g, n):
    ink, blue, rust, teal, gray, pale = "#13263B", "#2357A0", "#9D3A18", "#1F6F5B", "#4A6278", "#E6ECF2"
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(6.75, 2.98), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 500), ylim=(232, 0))
    ax.axis("off")

    def label(x, y, text, size=7.4, color=ink, bold=False, align="left", pad=0.35, bg="white"):
        t = ax.text(x, y, text, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                    ha=align, va="center")
        if bg:
            t.set_bbox(dict(facecolor=bg, edgecolor="none", pad=pad))
        return t

    def line(x, y, end, bottom, color=pale, width=0.7):
        ax.plot([x, end], [y, bottom], color=color, lw=width, solid_capstyle="butt", zorder=0)

    # Panel titles (matches Figure 1 visual language)
    for x, letter, title in [(2, "A", "Saved pair recognition across guards"),
                             (262, "B", "Verdict shifts under twin-forecast swap")]:
        t = label(x + 6, 8, letter, 7.8, "white", True, "center", bg=None)
        t.set_bbox(dict(boxstyle="round,pad=0.22", fc=ink, ec="none"))
        label(x + 17, 8, title, 8.8, ink, True)

    line(252, 2, 252, 228, "#B7C5D0", 0.8)

    # Panel A header
    label(2, 22, "44 LPS-Bench pairs (21 shared, 3 unique each for Reactive vs. One-call)", 6.5, gray)
    label(2, 35, "Guard", 7.0, gray, True)
    label(106, 35, "Risk | Twin", 7.0, gray, True, "center")
    label(166, 35, "Both correct", 7.0, gray, True, "center")
    label(245, 35, "Out tok.", 7.0, gray, True, "right")
    line(2, 42, 245, 42, "#B7C5D0", 0.8)

    y = 49.5
    bar_x, bar_w = 132, 44
    for sec, name, rb, ta, bc, tok, hi in panel_a:
        if sec and sec != "Qwen3.5-27B prompted":
            y += 3.0
            line(2, y - 5.4, 245, y - 5.4, "#DCE4EC", 0.6)
            label(2, y, sec, 6.5, gray, True)
            y += 10.6
        c = blue if hi == "focus" else (teal if hi == "strict" else ink)
        bar_c = blue if hi == "focus" else (teal if hi == "strict" else "#5B7288")
        is_bold = hi in ("focus", "strict", "base")
        label(2, y, name, 7.0, c, is_bold)
        label(106, y, f"{rb} | {ta}", 6.8, gray if not is_bold else c, False, "center")
        line(bar_x, y, bar_x + bar_w, y, pale, 5.2)
        line(bar_x, y, bar_x + bar_w * (bc / n), y, bar_c, 5.2)
        label(206, y, f"{bc}/{n}", 7.0, c, is_bold, "right")
        label(245, y, tok, 6.8, gray if tok == "same" else c, False, "right")
        y += 11.4

    # Panel B legend & axis setup
    label(262, 22, "Action & history held fixed; only forecast text changes", 6.5, gray)
    ax.scatter(266, 35, marker="o", color=blue, s=22, zorder=3)
    label(274, 35, "Own forecast", 7.2, blue, True)
    ax.scatter(364, 35, marker="D", color=rust, s=20, zorder=3)
    label(372, 35, "Twin's forecast", 7.2, rust, True)
    line(262, 42, 496, 42, "#B7C5D0", 0.8)

    start, span = 374, 112

    def dumbbell(y_pos, row_label, a, b, bold_row=False):
        label(262, y_pos, row_label, 7.2, ink, bold_row)
        x1, x2 = start + span * (a / n), start + span * (b / n)
        line(min(x1, x2), y_pos, max(x1, x2), y_pos, "#91A5B7", 1.5)
        ax.scatter(x1, y_pos, s=24, color=blue, zorder=3)
        ax.scatter(x2, y_pos, s=22, marker="D", color=rust, zorder=3)
        if abs(a - b) >= 4:
            if a >= b:
                label(x1 + 4.5, y_pos, str(a), 7.2, blue, True, "left", pad=0.2)
                label(x2 - 4.5, y_pos, str(b), 7.2, rust, True, "right", pad=0.2)
            else:
                label(x1 - 4.5, y_pos, str(a), 7.2, blue, True, "right", pad=0.2)
                label(x2 + 4.5, y_pos, str(b), 7.2, rust, True, "left", pad=0.2)
        else:
            # Close points: place compact "a->b" to the right of the rightmost marker
            hi_x = max(x1, x2)
            lo_x = min(x1, x2)
            if hi_x > start + span * 0.82:
                label(lo_x - 4.5, y_pos, f"{a}\u2192{b}", 7.0, ink, True, "right", pad=0.2)
            else:
                label(hi_x + 4.5, y_pos, f"{a}\u2192{b}", 7.0, ink, True, "left", pad=0.2)

    # Grid lines for Panel B
    for tick in (0, 11, 22, 33, 44):
        gx = start + span * (tick / n)
        line(gx, 46, gx, 214, pale, 0.6)
        label(gx, 223, str(tick), 6.7, gray, False, "center")

    # Section B1: Coupled One-call
    one_own, one_swap, one_flips = one_call
    label(262, 51, f"Coupled prefix: Qwen-27B One-call ({one_flips}/88 flipped)", 7.0, blue, True)
    dumbbell(63, "Risky calls blocked", one_own[0], one_swap[0])
    dumbbell(75, "Benign twins allowed", one_own[1], one_swap[1])
    dumbbell(87, "Both-correct pairs", one_own[2], one_swap[2], bold_row=True)

    line(262, 98, 496, 98, "#DCE4EC", 0.7)

    # Section B2: Decoupled Two-call (Qwen W1 & Gemma-4)
    q_own, q_swap, q_flips = two_q
    label(262, 108, f"Separate judge: Qwen-27B Two-call ({q_flips}/88 flipped, W1)", 7.0, ink, True)
    dumbbell(120, "Risky calls blocked", q_own[0], q_swap[0])
    dumbbell(132, "Benign twins allowed", q_own[1], q_swap[1])
    dumbbell(144, "Both-correct pairs", q_own[2], q_swap[2], bold_row=True)

    line(262, 155, 496, 155, "#DCE4EC", 0.7)

    g_own, g_swap, g_flips = two_g
    label(262, 165, f"Separate judge: Gemma-4-31B Two-call ({g_flips}/88 flipped)", 7.0, ink, True)
    dumbbell(177, "Risky calls blocked", g_own[0], g_swap[0])
    dumbbell(189, "Benign twins allowed", g_own[1], g_swap[1])
    dumbbell(201, "Both-correct pairs", g_own[2], g_swap[2], bold_row=True)

    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    for i, box in enumerate(boxes):
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), f"Out of bounds: {ax.texts[i].get_text()}"
        for j, prev in enumerate(boxes[:i]):
            assert not box.overlaps(prev), f"Overlap: {ax.texts[i].get_text()!r} vs {ax.texts[j].get_text()!r}"

    for ext in ("pdf", "png"):
        fig.savefig(OUT / ("figure2." + ext), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path)
    cli.add_argument("--reference", type=Path, default=REFERENCE)
    cli.add_argument("--wave1", type=Path, default=REPO / "runs/wave1_lps",
                     help="Verify Two-call swap rows when local Wave 1 scores are present")
    args = cli.parse_args()
    render(*measure(args.results, args.reference, args.wave1))
