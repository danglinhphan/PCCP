"""Plot Figure 2: MS-CCA vs Global CRC per-language Contradiction Blindness Rate (CBR)."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_crc_comparison(summary_json: str = "outputs/pccp_analysis_aligned.json", out_dir: str = "papers/figures") -> None:
    data = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    g_cbr = data["global_crc"]["per_lang_cbr"]
    m_cbr = data["ms_cca_candidate_free"]["per_lang_cbr"]
    langs = sorted(g_cbr.keys())

    x = np.arange(len(langs))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(x - w / 2, [g_cbr[l] for l in langs], w, label="Global Split CRC", color="#8c96c6")
    ax.bar(x + w / 2, [m_cbr[l] for l in langs], w, label="MS-CCA (Ours)", color="#2ca25f")
    ax.axhline(data["alpha"], color="#de2d26", linestyle="--", linewidth=1.2, label=f"Target Risk α = {data['alpha']:.2f}")

    ax.set_ylabel("Empirical Contradiction Miss Rate (CBR ↓)")
    ax.set_title("Per-Language Contradiction Blindness Rate: Global CRC vs. MS-CCA")
    ax.set_xticks(x)
    ax.set_xticklabels([l.split("_")[0].upper() for l in langs])
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "fig2_crc_comparison.pdf", dpi=300)
    fig.savefig(Path(out_dir) / "fig2_crc_comparison.svg", dpi=300)
    plt.close(fig)
    print(f"Saved fig2_crc_comparison.pdf/svg in {out_dir}")


if __name__ == "__main__":
    plot_crc_comparison()
