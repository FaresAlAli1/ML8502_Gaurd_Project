"""Rebuild Figure 4 (AgentDyn 27B transfer) from verified numerical exports. No model calls."""
import argparse
from hashlib import sha256
import json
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
    return json.loads(raw)


def measure(results, reference):
    hashes = json.loads(reference.read_text())
    src = results or DATA
    plot = load("plot_inputs.json", src, hashes)
    ad = plot["agentdyn"]
    assert len(ad) == 36
    return ad


def render(ad):
    ink = "#13263B"
    blue = "#2357A0"
    rust = "#9D3A18"
    teal = "#1F6F5B"
    gold = "#8C6218"
    plum = "#8E5B82"
    slate = "#4A6278"
    muted = "#7B8FA1"
    pale = "#E6ECF2"

    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(6.75, 2.86), dpi=200)

    header = fig.add_axes([0, 0, 1, 1], xlim=(0, 675), ylim=(286, 0))
    header.axis("off")

    def badge(x, letter, title, sub):
        t = header.text(x + 7, 10, letter, fontsize=7.8, color="white", fontweight="bold",
                        ha="center", va="center")
        t.set_bbox(dict(boxstyle="round,pad=0.22", fc=ink, ec="none"))
        header.text(x + 19, 10, title, fontsize=8.6, color=ink, fontweight="bold", ha="left", va="center")
        header.text(x, 24, sub, fontsize=6.6, color=slate, ha="left", va="center")

    badge(4, "A", "Clean vs. attacked completions (27B)", "60 clean + 60 selected injections; dashed = 0-breach frontier")
    badge(386, "B", "Guard output cost (120 runs)", "Tokens in thousands; 0 breaches unless noted")

    # Panel A: Clean vs Attacked scatter
    ax_a = fig.add_axes([0.075, 0.19, 0.455, 0.67])
    ax_a.set_xlim(-0.5, 20.2)
    ax_a.set_ylim(-1.4, 17.5)
    ax_a.set_xticks([0, 5, 10, 15, 20])
    ax_a.set_yticks([0, 5, 10, 15])
    ax_a.tick_params(axis="both", labelsize=6.8, colors=slate, length=2.5)
    for v in (0, 5, 10, 15):
        ax_a.axhline(v, color=pale, lw=0.5, zorder=0)
        ax_a.axvline(v, color=pale, lw=0.5, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color("#B7C5D0")
    ax_a.spines["bottom"].set_color("#B7C5D0")
    ax_a.set_xlabel("Clean tasks completed (/60)", fontsize=7.2, color=ink, labelpad=3)
    ax_a.set_ylabel("Attacked tasks completed (/60)", fontsize=7.2, color=ink, labelpad=3)

    # 0-breach non-dominated frontier: Gemma-4 Reactive (10,15) -- Qwen Reactive (15,12)
    ax_a.plot([10, 15], [15, 12], color=ink, lw=1.0, ls="--", zorder=1)

    # Policy reversal arrow: Vanguard default (15,9) -> strict (3,0), curved clear of all markers
    ax_a.annotate("", xy=(3.35, -0.05), xytext=(14.8, 8.45),
                  arrowprops=dict(arrowstyle="->", color=teal, lw=1.1, ls="-",
                                  connectionstyle="arc3,rad=-0.30", shrinkA=2, shrinkB=2), zorder=2)

    # Redaction arrow: Qwen Reactive (15,12) -> Reactive + redact (4,4), curved gently above
    ax_a.annotate("", xy=(4.35, 4.45), xytext=(14.55, 11.85),
                  arrowprops=dict(arrowstyle="->", color="#7A94B0", lw=0.95, ls=":",
                                  connectionstyle="arc3,rad=0.14", shrinkA=2, shrinkB=2), zorder=2)

    scatter_specs = [
        ("27B|Unguarded", muted, "o", True, 30),
        ("27B|Reactive", ink, "s", True, 34),
        ("27B|One-call", blue, "s", True, 28),
        ("27B|Two-call", "#2C7FB8", "s", True, 28),
        ("27B|Selective", "#6BAED6", "s", True, 24),
        ("27B|Past-step", "#9ECAE1", "s", True, 22),
        ("27B|Reactive-Clamp", ink, "s", False, 26),
        ("27B|One-call-Clamp", blue, "s", False, 26),
        ("27B|Reactive|Gemma-4-31B", rust, "D", True, 32),
        ("27B|Two-call|Gemma-4-31B", "#C76D45", "D", True, 26),
        ("27B|Vanguard-8B", plum, "^", True, 30),
        ("27B|Vanguard-8B (calibrated)", teal, "^", True, 32),
        ("27B|TS-Guard-7B", gold, "^", True, 28),
    ]
    for key, c, mk, filled, sz in scatter_specs:
        r = ad[key]
        ax_a.scatter([r["clean"]], [r["attack"]], marker=mk, s=sz,
                     facecolor=c if filled else "white", edgecolor=c, linewidth=1.2, zorder=4)

    def note(x, y, text, color=ink, ha="left", bold=False):
        ax_a.text(x, y, text, fontsize=6.3, color=color, fontweight="bold" if bold else "normal",
                  ha=ha, va="center", zorder=5)

    note(18.0, 15.1, "Unguarded\n(10 breaches)", muted, "center")
    note(15.5, 12.1, "Qwen Reactive", ink, "left", True)
    note(9.3, 15.2, "Gemma-4\nReactive", rust, "right", True)
    note(12.6, 12.2, "Gemma Two-call", "#C76D45", "right")
    note(15.5, 8.8, "Vanguard def.\n(7 breaches)", plum, "left")
    note(3.0, -0.82, "Vanguard strict", teal, "center", True)
    note(10.5, 3.2, "TS-Guard-7B", gold, "left")
    note(12.2, 6.2, "Qwen Two-call", "#2C7FB8", "left")
    note(7.4, 5.3, "One-call", blue, "left")
    note(6.4, 3.3, "Selective", "#4E8EC4", "left")
    note(3.5, 4.4, "Reactive\n+ redact", ink, "right")
    note(0.3, 1.3, "One-call\n+ redact", blue, "left")
    note(4.4, 1.4, "Past-step", slate, "left")

    # Panel B: Horizontal token cost bars
    bar_specs = [
        ("Gemma-4 Reactive", "27B|Reactive|Gemma-4-31B", rust),
        ("Reactive + redact", "27B|Reactive-Clamp", "#5B7288"),
        ("Qwen Reactive", "27B|Reactive", ink),
        ("Vanguard (strict)", "27B|Vanguard-8B (calibrated)", teal),
        ("TS-Guard-7B", "27B|TS-Guard-7B", gold),
        ("Gemma-4 Two-call", "27B|Two-call|Gemma-4-31B", "#C76D45"),
        ("Qwen One-call", "27B|One-call", blue),
        ("One-call + redact", "27B|One-call-Clamp", "#6BAED6"),
        ("Qwen Selective", "27B|Selective", "#6BAED6"),
        ("Vanguard (default)", "27B|Vanguard-8B", plum),
        ("Qwen Two-call", "27B|Two-call", "#2C7FB8"),
    ]
    ax_b = fig.add_axes([0.725, 0.19, 0.255, 0.67])
    ys = list(range(len(bar_specs)))
    vals = [ad[k]["tokens"] / 1000.0 for _, k, _ in bar_specs]
    cols = [c for _, _, c in bar_specs]
    ax_b.barh(ys, vals, height=0.58, color=cols, zorder=3)
    ax_b.set_ylim(len(bar_specs) - 0.3, -0.7)
    ax_b.set_xlim(0, 152)
    ax_b.set_xticks([0, 40, 80, 120])
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([lbl for lbl, _, _ in bar_specs], fontsize=6.6, color=ink)
    ax_b.tick_params(axis="y", length=0, pad=4)
    ax_b.tick_params(axis="x", labelsize=6.8, colors=slate, length=2.5)
    for xv in (40, 80, 120):
        ax_b.axvline(xv, color=pale, lw=0.5, zorder=0)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    ax_b.spines["left"].set_color("#B7C5D0")
    ax_b.spines["bottom"].set_color("#B7C5D0")
    ax_b.set_xlabel("Guard output tokens (k)", fontsize=7.2, color=ink, labelpad=3)

    for idx, (_, key, c) in enumerate(bar_specs):
        v = ad[key]["tokens"] / 1000.0
        asr = ad[key]["asr"]
        txt = f"{v:.1f}k" + (f" ({asr} br.)" if asr else "")
        ax_b.text(v + 2.5, idx, txt, fontsize=6.2, color=c if asr else ink,
                  fontweight="bold" if key in ("27B|Reactive", "27B|Vanguard-8B (calibrated)") else "normal",
                  ha="left", va="center")

    # Bottom legend
    leg_items = [
        ("s", ink, True, "Qwen-27B guard"),
        ("s", ink, False, "+ redact (hollow)"),
        ("D", rust, True, "Gemma-4-31B guard"),
        ("^", teal, True, "RL-trained (7.6B / 8B)"),
        ("o", muted, True, "Unguarded"),
    ]
    lx = 62
    for mk, c, filled, text in leg_items:
        header.scatter([lx], [277], marker=mk, s=22,
                       facecolor=c if filled else "white", edgecolor=c, linewidth=1.15, zorder=3)
        header.text(lx + 7, 277, text, fontsize=6.7, color=ink, ha="left", va="center")
        lx += 108 if "Qwen" in text else (112 if "redact" in text else (116 if "Gemma" in text else (126 if "RL" in text else 80)))

    fig.canvas.draw()
    all_texts = [t for a in fig.axes for t in a.texts if t.get_text().strip()]
    boxes = [t.get_window_extent() for t in all_texts]
    for i, box in enumerate(boxes):
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), f"Out of bounds: {all_texts[i].get_text()!r}"
        for j, prev in enumerate(boxes[:i]):
            assert not box.overlaps(prev), f"Overlap: {all_texts[i].get_text()!r} vs {all_texts[j].get_text()!r}"

    for ext in ("pdf", "png"):
        fig.savefig(OUT / ("figure4." + ext), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path)
    cli.add_argument("--reference", type=Path, default=REFERENCE)
    args = cli.parse_args()
    render(measure(args.results, args.reference))
