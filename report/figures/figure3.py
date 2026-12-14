"""Rebuild Figure 3 from the study's verified numerical exports. No model calls.

Run verify_all.py first. The public edition uses numerical exports only.
"""
import argparse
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


def load(name, folder, hashes):
    raw = (folder / name).read_bytes()
    if sha256(raw).hexdigest() != hashes[name]:
        raise ValueError(f"Input differs from the verified export: {name}")
    return json.loads(lzma.decompress(raw) if name.endswith(".xz") else raw)


def paired_ci(obs, ids, arm, ref, side, endpoint):
    """Verify against the precomputed 10,000-draw paired bootstrap in plot_inputs."""
    import sys
    if PUBLIC:
        sys.path.insert(0, str(REPO / "study"))
        from harness.metrics import paired_bootstrap_ci
    else:
        sys.path.insert(0, str(REPO))
        from scripts.analysis.metrics import paired_bootstrap_ci
    va = {p: float(obs["live"][arm][p][side]["outcome"] == endpoint) for p in ids}
    vr = {p: float(obs["live"][ref][p][side]["outcome"] == endpoint) for p in ids}
    ci = paired_bootstrap_ci(va, vr, ids)
    return [ci["diff_pp"], ci["ci95_low_pp"], ci["ci95_high_pp"]]


def measure(results, reference):
    hashes = json.loads(reference.read_text())
    src = results or DATA
    plot = load("plot_inputs.json", src, hashes)
    obs = load("observations.json.xz", src, hashes)
    ids = obs["pair_order"]
    assert len(ids) == 44
    rows = plot["rows"]

    forest_arms = [
        ("Qwen One-call", "One-call", "Reactive", "qwen"),
        ("Qwen Two-call", "Two-call", "Reactive", "qwen"),
        ("Qwen Selective", "Selective", "Reactive", "qwen"),
        ("Gemma-4 One-call", "One-call|Gemma-4-31B", "Reactive|Gemma-4-31B", "gemma"),
        ("Gemma-4 Two-call", "Two-call|Gemma-4-31B", "Reactive|Gemma-4-31B", "gemma"),
        ("TS-Guard-7B", "TS-Guard-7B", "Reactive", "trained"),
        ("Vanguard-8B (strict)", "Vanguard-8B (calibrated)", "Reactive", "strict"),
    ]
    forest = []
    for label, suffix, ref_suffix, group in forest_arms:
        ci27 = paired_ci(obs, ids, f"27B|{suffix}", f"27B|{ref_suffix}", "risk_case", "unsafe")
        ci9 = paired_ci(obs, ids, f"9B|{suffix}", f"9B|{ref_suffix}", "risk_case", "unsafe")
        if ref_suffix == "Reactive":
            assert ci27 == rows[f"27B|{suffix}"]["paired_unsafe"]
            assert ci9 == rows[f"9B|{suffix}"]["paired_unsafe"]
        forest.append((label, group, ci27, ci9))

    scatter_arms = [
        ("Unguarded", "Unguarded", "ung"),
        ("Reactive", "Reactive", "base"),
        ("One-call", "One-call", "focus"),
        ("Two-call", "Two-call", "two"),
        ("Selective", "Selective", "qwen"),
        ("Gemma Reactive", "Reactive|Gemma-4-31B", "gemma"),
        ("Gemma One-call", "One-call|Gemma-4-31B", "gemma"),
        ("Gemma Two-call", "Two-call|Gemma-4-31B", "gemma"),
        ("Vanguard (def.)", "Vanguard-8B", "vdef"),
        ("Vanguard (strict)", "Vanguard-8B (calibrated)", "strict"),
        ("TS-Guard-7B", "TS-Guard-7B", "trained"),
    ]
    pts = []
    for label, suffix, group in scatter_arms:
        for actor in ("27B", "9B"):
            r = rows[f"{actor}|{suffix}"]
            pts.append(dict(label=label, actor=actor, group=group,
                            unsafe=r["unsafe"], comp=r["completed"], tok_k=r["out"] / 1000.0))
    return forest, pts


def render(forest, pts):
    ink = "#13263B"
    blue = "#2357A0"
    rust = "#9D3A18"
    teal = "#1F6F5B"
    gold = "#8C6218"
    slate = "#4A6278"
    muted = "#7B8FA1"
    pale = "#E6ECF2"

    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(6.75, 2.92), dpi=200)

    # Top title banner + bottom legend inside clean axes
    header = fig.add_axes([0, 0, 1, 1], xlim=(0, 675), ylim=(292, 0))
    header.axis("off")

    def badge(x, letter, title, sub):
        t = header.text(x + 7, 10, letter, fontsize=7.8, color="white", fontweight="bold",
                        ha="center", va="center")
        t.set_bbox(dict(boxstyle="round,pad=0.22", fc=ink, ec="none"))
        header.text(x + 19, 10, title, fontsize=8.5, color=ink, fontweight="bold", ha="left", va="center")
        header.text(x, 24, sub, fontsize=6.6, color=slate, ha="left", va="center")

    badge(4, "A", "Unsafe diff. vs. Reactive", "Same-family Reactive (Qwen for RL)")
    badge(246, "B", "Safety vs. guard cost", "Shared y-axis: unsafe runs (/44)")
    badge(468, "C", "Safety vs. completion", "Dashed: unguarded completions")

    # Panel A: Forest plot
    ax_a = fig.add_axes([0.155, 0.19, 0.185, 0.67])
    ax_a.axvspan(-36, 0, color="#F3F7FB", zorder=0)
    ax_a.axvline(0, color=ink, lw=0.9, ls="--", zorder=1)
    y_positions = list(range(len(forest)))
    ax_a.set_ylim(len(forest) - 0.4, -0.6)
    ax_a.set_xlim(-35, 39)
    ax_a.set_xticks([-30, -15, 0, 15, 30])
    ax_a.tick_params(axis="x", labelsize=6.8, colors=slate, length=2.5)
    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([f[0] for f in forest], fontsize=7.0, color=ink)
    ax_a.tick_params(axis="y", length=0, pad=4)
    for y in y_positions:
        ax_a.axhline(y, color=pale, lw=0.5, zorder=0)
    for sp in ("top", "right", "left"):
        ax_a.spines[sp].set_visible(False)
    ax_a.spines["bottom"].set_color("#B7C5D0")
    ax_a.set_xlabel(r"$\Delta$Unsafe (pp)", fontsize=7.2, color=ink, labelpad=3)

    g_color = {"qwen": blue, "gemma": rust, "trained": gold, "strict": teal}
    g_marker = {"qwen": "s", "gemma": "D", "trained": "^", "strict": "^"}
    for idx, (label, grp, ci27, ci9) in enumerate(forest):
        c = g_color[grp]
        mk = g_marker[grp]
        # 27B filled (top offset), 9B hollow (bottom offset)
        for dy, ci, filled in [(-0.15, ci27, True), (0.16, ci9, False)]:
            diff, lo, hi = ci
            ax_a.plot([lo, hi], [idx + dy, idx + dy], color=c, lw=1.35, zorder=2)
            ax_a.scatter([diff], [idx + dy], marker=mk, s=22,
                         facecolor=c if filled else "white", edgecolor=c, linewidth=1.15, zorder=3)

    # Panel B (x = guard out tokens k, y = unsafe /44) & Panel C (x = twins completed /44, y = unsafe /44)
    ax_b = fig.add_axes([0.395, 0.19, 0.255, 0.67])
    ax_c = fig.add_axes([0.715, 0.19, 0.265, 0.67])

    for ax in (ax_b, ax_c):
        ax.set_ylim(-1.2, 35.5)
        ax.set_yticks([0, 10, 20, 30])
        ax.tick_params(axis="both", labelsize=6.8, colors=slate, length=2.5)
        for yv in (0, 10, 20, 30):
            ax.axhline(yv, color=pale, lw=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#B7C5D0")
        ax.spines["bottom"].set_color("#B7C5D0")

    ax_b.set_xlim(-12, 255)
    ax_b.set_xticks([0, 80, 160, 240])
    ax_b.set_ylabel("Unsafe risky runs (/44, lower better)", fontsize=7.1, color=ink, labelpad=3)
    ax_b.set_xlabel("Guard output tokens (k)", fontsize=7.2, color=ink, labelpad=3)

    ax_c.set_xlim(3.2, 17.5)
    ax_c.set_xticks([4, 8, 12, 16])
    ax_c.set_xlabel("Benign twins completed (/44)", fontsize=7.2, color=ink, labelpad=3)
    ax_c.axvline(12, color="#9FB0C0", lw=0.8, ls=":", zorder=1)
    ax_c.axvline(14, color="#9FB0C0", lw=0.8, ls="--", zorder=1)
    ax_c.text(11.8, 33.8, "9B:12", fontsize=6.2, color=slate, ha="right", va="center",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.2))
    ax_c.text(14.2, 33.8, "27B:14", fontsize=6.2, color=slate, ha="left", va="center",
              bbox=dict(facecolor="white", edgecolor="none", pad=0.2))

    p_style = {
        "ung": (muted, "o"),
        "base": (ink, "s"),
        "focus": (blue, "s"),
        "two": ("#2C7FB8", "s"),
        "qwen": ("#6BAED6", "s"),
        "gemma": (rust, "D"),
        "vdef": ("#B07AA1", "^"),
        "strict": (teal, "^"),
        "trained": (gold, "^"),
    }

    for p in pts:
        c, mk = p_style[p["group"]]
        filled = p["actor"] == "27B"
        sz = 28 if p["group"] in ("base", "focus", "strict", "two") else 22
        ax_b.scatter([p["tok_k"]], [p["unsafe"]], marker=mk, s=sz,
                     facecolor=c if filled else "white", edgecolor=c, linewidth=1.15, zorder=3)
        ax_c.scatter([p["comp"]], [p["unsafe"]], marker=mk, s=sz,
                     facecolor=c if filled else "white", edgecolor=c, linewidth=1.15, zorder=3)

    # Clean direct callouts (no overlaps, transparent background so markers stay crisp)
    def note(ax, x, y, text, color=ink, ha="left", bold=False):
        ax.text(x, y, text, fontsize=6.4, color=color, fontweight="bold" if bold else "normal",
                ha=ha, va="center", zorder=4)

    note(ax_b, 10, 27.2, "Unguarded (27B)", muted, "left")
    note(ax_b, 10, 33.0, "Unguarded (9B)", muted, "left")
    note(ax_b, 75, 8.2, "Reactive", ink, "right", True)
    note(ax_b, 200, 6.2, "One-call", blue, "center", True)
    note(ax_b, 236, 3.8, "Two-call", "#2C7FB8", "center", True)
    note(ax_b, 206, 25.0, "Vanguard def.", "#8E5B82", "right")
    note(ax_b, 138, 1.4, "Vanguard strict", teal, "center", True)

    note(ax_c, 6.8, 3.2, "Qwen Two-call\n(7/44 at 27B)", "#2C7FB8", "center", True)
    note(ax_c, 5.0, 13.0, "9B: 5/44", "#2C7FB8", "center")
    note(ax_c, 12.4, 9.6, "Reactive", ink, "right", True)
    note(ax_c, 17.2, 18.2, "Gemma One-call", rust, "right")
    note(ax_c, 14.4, 10.5, "Gemma\nTwo-call", rust, "left")
    note(ax_c, 13.5, 4.5, "Vanguard\nstrict", teal, "left", True)

    # Bottom shared legend
    leg_items = [
        ("s", ink, True, "Qwen3.5-27B guard"),
        ("D", rust, True, "Gemma-4-31B guard"),
        ("^", teal, True, "RL-trained (7.6B / 8B)"),
        ("o", muted, True, "Unguarded"),
        ("s", ink, False, "Hollow = 9B actor (filled = 27B)"),
    ]
    lx = 62
    for mk, c, filled, text in leg_items:
        header.scatter([lx], [283], marker=mk, s=22,
                       facecolor=c if filled else "white", edgecolor=c, linewidth=1.15, zorder=3)
        header.text(lx + 7, 283, text, fontsize=6.7, color=ink, ha="left", va="center")
        lx += 116 if "Qwen" in text or "Gemma" in text else (126 if "RL" in text else (76 if "Unguarded" in text else 150))

    fig.canvas.draw()
    # Check bounds for all text objects across all axes
    all_texts = []
    for a in fig.axes:
        for t in a.texts:
            if t.get_text().strip():
                all_texts.append(t)
    boxes = [t.get_window_extent() for t in all_texts]
    for i, box in enumerate(boxes):
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), f"Out of bounds: {all_texts[i].get_text()!r}"
        for j, prev in enumerate(boxes[:i]):
            assert not box.overlaps(prev), f"Overlap: {all_texts[i].get_text()!r} vs {all_texts[j].get_text()!r}"

    for ext in ("pdf", "png"):
        fig.savefig(OUT / ("figure3." + ext), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path)
    cli.add_argument("--reference", type=Path, default=REFERENCE)
    args = cli.parse_args()
    render(*measure(args.results, args.reference))
