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


def _box(ax, x, y, w, h, fc="white", ec=BORDER, lw=1.2, pad=0.12, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.18",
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
    fig, ax = plt.subplots(figsize=(12.0, 4.35), dpi=300)
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # 3 background panel cards
    _box(ax, 0.15, 0.15, 3.75, 4.05, fc=PANEL_BG, ec="none", pad=0.0)
    _box(ax, 4.05, 0.15, 3.85, 4.05, fc=PANEL_BG, ec="none", pad=0.0)
    _box(ax, 8.05, 0.15, 3.80, 4.05, fc=PANEL_BG, ec="none", pad=0.0)

    # Panel titles
    ax.text(2.025, 3.92, "1. Parity-Controlled Haystacks", ha="center", va="center", fontsize=11.5, fontweight="bold", color=TEXT_DARK)
    ax.text(5.975, 3.92, "2. Internal vs. Surface Probing", ha="center", va="center", fontsize=11.5, fontweight="bold", color=TEXT_DARK)
    ax.text(9.95, 3.92, "3. Conformal Abstention (MS-CCA)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=TEXT_DARK)

    # ---------------- PANEL 1 ----------------
    # Word-Matched box
    ax.text(2.025, 3.45, "Word-Matched (Uncontrolled)", ha="center", va="center", fontsize=9.2, color=TEXT_MUTED)
    _box(ax, 0.35, 2.22, 3.35, 1.02, fc="white", ec=TEXT_DARK, lw=1.0, pad=0.05)
    # Unequal bars
    _box(ax, 0.48, 2.58, 1.15, 0.50, fc=BLUE, ec="none", pad=0.0, zorder=3)
    _box(ax, 0.72, 2.55, 0.15, 0.56, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, zorder=4)
    _box(ax, 1.73, 2.66, 1.84, 0.34, fc=GRAY_BAR, ec="none", pad=0.0, zorder=3)
    _box(ax, 3.05, 2.63, 0.15, 0.40, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, zorder=4)
    ax.text(1.055, 2.36, "Language A", ha="center", va="center", fontsize=8.3, color=TEXT_DARK)
    ax.text(2.65, 2.36, "Language B", ha="center", va="center", fontsize=8.3, color=TEXT_DARK)

    # Token-Matched box
    ax.text(2.025, 1.88, r"Token-Matched ($\leq$5 tok, 0% entity overlap)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEXT_DARK)
    _box(ax, 0.35, 0.58, 3.35, 1.08, fc="white", ec=TEXT_DARK, lw=1.2, pad=0.05)
    # Equal bars, centered needles
    _box(ax, 0.48, 0.96, 1.48, 0.52, fc=BLUE, ec="none", pad=0.0, zorder=3)
    _box(ax, 1.14, 0.93, 0.16, 0.58, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, zorder=4)
    _box(ax, 2.08, 0.96, 1.48, 0.52, fc=GRAY_BAR, ec="none", pad=0.0, zorder=3)
    _box(ax, 2.74, 0.93, 0.16, 0.58, fc=AMBER, ec=AMBER_EDGE, lw=0.8, pad=0.0, zorder=4)
    ax.text(1.22, 0.74, "Language A", ha="center", va="center", fontsize=8.3, color=TEXT_DARK)
    ax.text(2.82, 0.74, "Language B", ha="center", va="center", fontsize=8.3, color=TEXT_DARK)

    # ---------------- PANEL 2 ----------------
    # Open Multilingual LLM box
    _box(ax, 4.30, 1.52, 1.35, 1.12, fc="white", ec=TEXT_DARK, lw=1.2, pad=0.06)
    ax.text(4.975, 2.20, "Open\nMultilingual\nLLM", ha="center", va="center", fontsize=9.5, fontweight="bold", color=TEXT_DARK)
    ax.text(4.975, 1.70, "(7 models, 3B–14B)", ha="center", va="center", fontsize=7.6, color=TEXT_MUTED)

    # Arrows from Panel 1 to LLM
    _arrow(ax, 3.75, 2.72, 4.24, 2.22, color=GRAY_BAR, lw=1.7)
    _arrow(ax, 3.75, 1.15, 4.24, 1.92, color=BLUE, lw=1.9)

    # Top branch: Greedy Surface Answer
    _box(ax, 6.22, 2.52, 1.48, 0.96, fc="white", ec=GRAY_BAR, lw=1.2, pad=0.06)
    ax.text(6.96, 3.16, "Greedy Surface\nAnswer", ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEXT_DARK)
    ax.text(6.96, 2.70, "0%–27% reported\n63%–83% $L_q$ bias", ha="center", va="center", fontsize=7.6, color=TEXT_MUTED)

    # Bottom branch: Prefill Hidden States [L/2, L] with twin-Gaussian plot
    _box(ax, 6.22, 0.72, 1.48, 1.12, fc="white", ec=BLUE, lw=1.4, pad=0.06)
    # Mini Gaussian separation curve inside bottom card
    gx = np.linspace(6.35, 7.57, 120)
    g0 = 0.92 + 0.72 * np.exp(-((gx - 6.72) / 0.16) ** 2)
    g1 = 0.92 + 0.78 * np.exp(-((gx - 7.20) / 0.16) ** 2)
    ax.fill_between(gx, 0.92, g0, color=BLUE_LIGHT, alpha=0.55, zorder=3)
    ax.fill_between(gx, 0.92, g1, color=BLUE, alpha=0.75, zorder=3)
    ax.plot([6.35, 7.57], [0.92, 0.92], color=TEXT_DARK, lw=0.8, zorder=4)
    ax.text(6.96, 0.45, "Prefill States $[L/2, L]$\n(0.93–0.999 AUROC)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEXT_DARK)

    # Arrows from LLM to branches
    _arrow(ax, 5.71, 2.25, 6.16, 2.98, color=GRAY_BAR, lw=1.7, rad=-0.12)
    _arrow(ax, 5.71, 1.85, 6.16, 1.28, color=BLUE, lw=1.9, rad=0.12)
    ax.text(6.96, 2.18, "Decoding suppression\n(<think> / steering)", ha="center", va="center", fontsize=7.3, style="italic", color=TEXT_MUTED)

    # ---------------- PANEL 3 ----------------
    # Diamond: Adaptive Shrinkage Threshold
    cx, cy = 9.05, 2.02
    dx, dy = 0.78, 0.68
    diamond = Polygon(
        [(cx - dx, cy), (cx, cy + dy), (cx + dx, cy), (cx, cy - dy)],
        closed=True, facecolor="white", edgecolor=TEXT_DARK, linewidth=1.3, zorder=3,
    )
    ax.add_patch(diamond)
    ax.text(cx, cy + 0.04, "Adaptive\nShrinkage\nThreshold $\\hat{\\tau}_L$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=TEXT_DARK, zorder=4)

    # Arrow from Prefill States to Diamond
    _arrow(ax, 7.76, 1.28, cx - dx - 0.03, cy, color=BLUE, lw=1.9, rad=0.12)

    # Top output: Emit Single Answer
    _box(ax, 10.45, 2.55, 1.22, 0.88, fc=GRAY_BOX, ec=BORDER, lw=1.0, pad=0.05)
    ax.text(11.06, 2.99, "Emit Single\nAnswer", ha="center", va="center", fontsize=9.0, fontweight="bold", color=TEXT_DARK)
    _arrow(ax, cx, cy + dy + 0.02, 10.38, 2.99, color=GRAY_BAR, lw=1.7, rad=-0.15)
    ax.text(9.85, 3.18, "$S(x) < \\hat{\\tau}_L$", ha="center", va="center", fontsize=8.2, color=TEXT_MUTED)

    # Bottom output: Abstain / Flag Conflict
    _box(ax, 10.45, 0.62, 1.22, 0.88, fc=BLUE, ec=BLUE, lw=1.0, pad=0.05)
    ax.text(11.06, 1.06, "Abstain /\nFlag Conflict", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white")
    _arrow(ax, cx, cy - dy - 0.02, 10.38, 1.06, color=BLUE, lw=1.9, rad=0.15)
    ax.text(9.85, 0.84, "$S(x) \\geq \\hat{\\tau}_L$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=BLUE)

    out_pdf = Path("paper_v4/figures/fig0_overview.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)

    scratch_png = Path("/Users/phandanglinh/.gemini/antigravity/brain/d1b17b36-e052-4fe0-a803-6d84a553644a/scratch/fig0_overview.png")
    scratch_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(scratch_png, bbox_inches="tight", pad_inches=0.04, dpi=200)
    plt.close(fig)
    print(f"Saved -> {out_pdf} and {scratch_png}")


if __name__ == "__main__":
    main()
