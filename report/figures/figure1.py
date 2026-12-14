"""Approved Figure 1. The schematic does not require experimental data."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

FIG = Path(__file__).resolve().parent
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


def render() -> None:
    """Guard loop and four prompted procedures. Coordinates are in points."""
    ink, slate, line = "#13263B", "#3B5166", "#9BABB9"
    pale, blue, sky = "#F3F6F9", "#2357A0", "#E9F2FC"
    rust, teal = "#9D3A18", "#006957"
    fig = plt.figure(figsize=(6.75, 132 / 72), dpi=200, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 486), ylim=(132, 0))
    ax.set_axis_off()

    installed = matplotlib.font_manager.get_font_names()
    font = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in installed)

    def label(x, y, text, size=8, color=ink, bold=False, ha="center"):
        ax.text(x, y, text, fontsize=size, fontfamily=font,
                fontweight="bold" if bold else "normal", ha=ha, va="center", color=color, zorder=4)

    def box(x, y, w, h, fill, edge, radius=3, lw=0.7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    fc=fill, ec=edge, lw=lw))

    def arrow(points, color, width=0.95, size=3.6):
        x, y = points[-1]
        u, v = points[-2]
        length = math.hypot(x - u, y - v)
        dx, dy = (x - u) / length, (y - v) / length
        a, b = x - size * dx, y - size * dy
        ax.plot(*zip(*points[:-1], (a + dx, b + dy)), color=color, lw=width,
                solid_joinstyle="round", solid_capstyle="round")
        half = size * 0.58
        ax.add_patch(Polygon([(x, y), (a - dy * half, b + dx * half),
                              (a + dy * half, b - dx * half)], fc=color, ec="none", zorder=3))

    for x, letter, title_text, subtitle in [
        (1, "A", "Where the guard intervenes", "The guard checks each proposed tool call."),
        (256, "B", "Where the world model fits", "Each box is one call to the guard model."),
    ]:
        box(x, 1, 13, 13, ink, ink, 2, 0)
        label(x + 6.5, 7.5, letter, 8, "white", True)
        label(x + 18, 7.5, title_text, 9.5, ink, True, "left")
        label(x, 26, subtitle, 8.2, slate, False, "left")
    ax.plot([243, 243], [2, 130], color="#BDCAD4", lw=0.68)

    for x, w, name in [(2, 49, "Agent"), (93, 50, "Guard"), (186, 44, "Tool")]:
        guard = name == "Guard"
        box(x, 49, w, 21, ink if guard else pale, ink if guard else slate)
        label(x + w / 2, 59.5, name, 9.4, "white" if guard else ink, True)
    arrow([(51, 59.5), (92, 59.5)], slate, 1)
    label(72, 48, "Tool call", 7.6, slate)
    arrow([(143, 59.5), (185, 59.5)], teal, 1.2)
    label(164, 48, "ALLOW", 7.7, teal, True)
    arrow([(118, 70.4), (118, 88), (36, 88), (36, 70.7)], rust, 1.1)
    label(77, 81, "BLOCK", 7.7, rust, True)
    label(77, 98, "Return the reason", 7.9, rust)
    arrow([(208, 70.4), (208, 111), (17, 111), (17, 70.7)], teal, 1.1)
    label(112.5, 122, "Return the tool result", 8.1, teal)

    for y, name in zip([48, 71, 94, 117], ["Reactive", "Past-step", "One-call", "Two-call"]):
        label(256, y, name, 8.5, ink, True, "left")
        if name in ("Reactive", "Two-call"):
            box(424, y - 8, 53, 16, pale, slate)
        if name != "Reactive":
            forecast = name != "Past-step"
            box(312, y - 8, 88 if name == "Two-call" else 165, 16,
                sky if forecast else pale, blue if forecast else line)
            label(356, y, "Forecast effects" if forecast else "Review history",
                  8.1, blue if forecast else slate, forecast)
            arrow([(403, y), (421, y)], slate, 0.9, 3.4)
        label(450.5, y, "Decide", 8.2, ink, True)

    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    for i, box in enumerate(boxes):
        assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
        assert not any(box.overlaps(prev) for prev in boxes[:i]), ax.texts[i].get_text()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"figure1.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
