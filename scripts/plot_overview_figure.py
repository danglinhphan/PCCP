"""Generate publication-grade vector Figure 1 overview diagram (paper_v4/figures/fig0_overview.pdf)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
})

BLUE = "#1D6FE2"
BLUE_LIGHT = "#4C8DF0"
AMBER = "#F2A93B"
AMBER_EDGE = "#B87514"
GRAY_BAR = "#9AA0A6"
GRAY_BOX = "#E2E5E9"
PANEL_BG = "#F6F8FA"
BORDER = "#D0D7DE"
TEXT_DARK = "#1F2328"
TEXT_MUTED = "#57606A"


def _box(ax, x, y, w, h, fc="white", ec=BORDER, lw=1.2, pad=0.12, rounding=0.16, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color=BLUE, lw=1.8, rad=0.0, ls="-", zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.5",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def main() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 3.85), dpi=300)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 3.85)
    ax.axis("off")

    # 3 background panel cards
    _box(ax, 0.15, 0.12, 3.75, 3.60, fc=PANEL_BG, ec="none", pad=0.0)
    _box(ax, 4.05, 0.12, 3.85, 3.60, fc=PANEL_BG, ec="none", pad=0.0)
    _box(ax, 8.05, 0.12, 3.80, 3.60, fc=PANEL_BG, ec="none", pad=0.0)

    # Panel titles
    ax.text(2.025, 3.48, "1. Parity-Controlled Haystacks", ha="center", va="center", fontsize=11.0, fontweight="bold", color=TEXT_DARK)
    ax.text(5.975, 3.48, "2. Internal vs. Surface Probing", ha="center", va="center", fontsize=11.0, fontweight="bold", color=TEXT_DARK)
    ax.text(9.95, 3.48, "3. Conformal Abstention (MS-CCA)", ha="center", va="center", fontsize=11.0, fontweight="bold", color=TEXT_DARK)

    # ---------------- PANEL 1 ----------------
    ax.text(2.025, 3.06, "Word-Matched (Uncontrolled)", ha="center", va="center", fontsize=9.0, color=TEXT_MUTED)
    _box(ax, 0.35, 1.98, 3.35, 0.90, fc="white", ec=TEXT_DARK, lw=1.0, pad=0.05)
    _box(ax, 0.48, 2.30, 1.15, 0.44, fc=BLUE, ec="none", pad=0.0, rounding=0.08, zorder=3)
    _box(ax, 0.72, 2.27, 0.14, 0.50, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, rounding=0.03, zorder=4)
    _box(ax, 1.73, 2.36, 1.84, 0.32, fc=GRAY_BAR, ec="none", pad=0.0, rounding=0.08, zorder=3)
    _box(ax, 3.05, 2.33, 0.14, 0.38, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, rounding=0.03, zorder=4)
    ax.text(1.055, 2.11, "Language A", ha="center", va="center", fontsize=8.2, color=TEXT_DARK)
    ax.text(2.65, 2.11, "Language B", ha="center", va="center", fontsize=8.2, color=TEXT_DARK)

    ax.text(2.025, 1.66, r"Token-Matched ($\leq 5$ tok, 0% entity overlap)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEXT_DARK)
    _box(ax, 0.35, 0.48, 3.35, 0.96, fc="white", ec=TEXT_DARK, lw=1.2, pad=0.05)
    _box(ax, 0.48, 0.82, 1.48, 0.46, fc=BLUE, ec="none", pad=0.0, rounding=0.08, zorder=3)
    _box(ax, 1.14, 0.79, 0.15, 0.52, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, rounding=0.03, zorder=4)
    _box(ax, 2.08, 0.82, 1.48, 0.46, fc=GRAY_BAR, ec="none", pad=0.0, rounding=0.08, zorder=3)
    _box(ax, 2.74, 0.79, 0.15, 0.52, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, rounding=0.03, zorder=4)
    ax.text(1.22, 0.63, "Language A", ha="center", va="center", fontsize=8.2, color=TEXT_DARK)
    ax.text(2.82, 0.63, "Language B", ha="center", va="center", fontsize=8.2, color=TEXT_DARK)

    # ---------------- PANEL 2 ----------------
    _box(ax, 4.30, 1.34, 1.35, 1.04, fc="white", ec=TEXT_DARK, lw=1.2, pad=0.06)
    ax.text(4.975, 1.98, "Open\nMultilingual\nLLM", ha="center", va="center", fontsize=9.4, fontweight="bold", color=TEXT_DARK)
    ax.text(4.975, 1.49, "(7 models, 3B–14B)", ha="center", va="center", fontsize=7.6, color=TEXT_MUTED)

    _arrow(ax, 3.75, 2.43, 4.24, 2.02, color=GRAY_BAR, lw=1.7)
    _arrow(ax, 3.75, 0.96, 4.24, 1.72, color=BLUE, lw=1.9)

    _box(ax, 6.22, 2.24, 1.48, 0.88, fc="white", ec=GRAY_BAR, lw=1.2, pad=0.06)
    ax.text(6.96, 2.83, "Greedy Surface\nAnswer", ha="center", va="center", fontsize=8.9, fontweight="bold", color=TEXT_DARK)
    ax.text(6.96, 2.41, "0%–27% reported\n63%–83% $L_q$ bias (6/7)", ha="center", va="center", fontsize=7.4, color=TEXT_MUTED)

    _box(ax, 6.22, 0.68, 1.48, 0.96, fc="white", ec=BLUE, lw=1.4, pad=0.06)
    gx = np.linspace(6.35, 7.57, 120)
    g0 = 0.82 + 0.56 * np.exp(-((gx - 6.72) / 0.16) ** 2)
    g1 = 0.82 + 0.62 * np.exp(-((gx - 7.20) / 0.16) ** 2)
    ax.fill_between(gx, 0.82, g0, color=BLUE_LIGHT, alpha=0.55, zorder=3)
    ax.fill_between(gx, 0.82, g1, color=BLUE, alpha=0.75, zorder=3)
    ax.plot([6.35, 7.57], [0.82, 0.82], color=TEXT_DARK, lw=0.8, zorder=4)
    ax.text(6.70, 1.48, "$c=0$", ha="center", va="center", fontsize=7.2, color=TEXT_MUTED, zorder=5)
    ax.text(7.22, 1.52, "$c=1$", ha="center", va="center", fontsize=7.2, fontweight="bold", color=BLUE, zorder=5)
    ax.text(6.96, 0.39, "Prefill States $[L/2, L]$\n(0.93–0.999 ID; 0.91–0.998 LORO)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=TEXT_DARK)

    _arrow(ax, 5.71, 2.04, 6.16, 2.68, color=GRAY_BAR, lw=1.7, rad=-0.12)
    _arrow(ax, 5.71, 1.66, 6.16, 1.16, color=BLUE, lw=1.9, rad=0.12)
    ax.text(6.96, 1.94, "Decoding suppression\n(<think> / steering)", ha="center", va="center", fontsize=7.2, style="italic", color=TEXT_MUTED)

    # ---------------- PANEL 3 ----------------
    cx, cy = 9.05, 1.84
    dx, dy = 0.76, 0.62
    diamond = Polygon(
        [(cx - dx, cy), (cx, cy + dy), (cx + dx, cy), (cx, cy - dy)],
        closed=True, facecolor="white", edgecolor=TEXT_DARK, linewidth=1.3, zorder=3,
    )
    ax.add_patch(diamond)
    ax.text(cx, cy + 0.03, "Adaptive\nShrinkage\nThreshold $\\hat{\\tau}_L$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEXT_DARK, zorder=4)

    _arrow(ax, 7.76, 2.68, cx - dx - 0.03, cy + 0.05, color=GRAY_BAR, lw=1.7, rad=-0.12)
    _arrow(ax, 7.76, 1.16, cx - dx - 0.03, cy - 0.05, color=BLUE, lw=1.9, rad=0.12)

    _box(ax, 10.45, 2.28, 1.22, 0.80, fc=GRAY_BOX, ec=BORDER, lw=1.0, pad=0.05)
    ax.text(11.06, 2.68, "Emit Single\nAnswer", ha="center", va="center", fontsize=8.8, fontweight="bold", color=TEXT_DARK)
    _arrow(ax, cx, cy + dy + 0.02, 10.38, 2.68, color=GRAY_BAR, lw=1.7, rad=-0.15)
    ax.text(9.85, 2.86, "$S(x) < \\hat{\\tau}_L$", ha="center", va="center", fontsize=8.0, color=TEXT_MUTED)

    _box(ax, 10.45, 0.60, 1.22, 0.80, fc=BLUE, ec=BLUE, lw=1.0, pad=0.05)
    ax.text(11.06, 1.00, "Abstain /\nFlag Conflict", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
    _arrow(ax, cx, cy - dy - 0.02, 10.38, 1.00, color=BLUE, lw=1.9, rad=0.15)
    ax.text(9.85, 0.78, "$S(x) \\geq \\hat{\\tau}_L$", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE)
    ax.text(11.06, 0.34, "$\\mathrm{CBR}_L \\leq \\alpha$ (Thm. 1)", ha="center", va="center", fontsize=7.4, color=TEXT_MUTED)

    out_pdf = Path("paper_v4/figures/fig0_overview.pdf")
    out_png = Path("paper_v4/figures/fig0_overview.png")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)
    print(f"Saved -> {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
