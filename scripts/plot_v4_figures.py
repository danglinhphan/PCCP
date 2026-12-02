"""V4 Publication-Grade Okabe-Ito Vector PDF Figures (paper_v4/figures/).
Fixes ALL V3 visual issues:
  - Plain 'CoT / <think>' label (no raw LaTeX leak)
  - All legends placed strictly outside above subplots (zero overlap with bars/curves)
  - Fig 4(b) plots BOTH Worst-Language CBR and Non-Conflict Coverage
  - 4-bit quantization moved to Appendix; Fig 4(c)-(d) highlight Few-Shot OOD MS-CCA recovery
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

MODEL_ORDER = [
    ("qwen3_4b", "Qwen3-4B"),
    ("qwen3_8b", "Qwen3-8B"),
    ("qwen3_14b", "Qwen3-14B (NF4)"),
    ("deepseek_r1_llama8b", "DS-R1-Llama-8B"),
    ("gemma3_4b", "Gemma-3-4B"),
    ("llama3_2_3b", "Llama-3.2-3B"),
    ("ministral_8b", "Ministral-8B"),
]


def main() -> None:
    pm = json.loads(Path("outputs/v4/paper_metrics.json").read_text())
    fig_dir = Path("paper_v4/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    avail = [(s, lbl) for s, lbl in MODEL_ORDER if s in pm["v4_headline"]["models"]]
    x = np.arange(len(avail))
    labels = [lbl for _, lbl in avail]

    # Fig 1: Epistemic-Surface Gap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.0, 1.7]})
    rep = [pm["v4_headline"]["models"][s]["surface_c1_report_rate"] * 100.0 for s, _ in avail]
    ax1.bar(x, rep, color=OKABE_ITO[1], width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right")
    ax1.set_ylabel("Surface Reporting (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) c=1 Surface Verbalization", pad=10)
    for i, v in enumerate(rep):
        ax1.text(i, v + 2.0, f"{v:.2f}%", ha="center", va="bottom", fontsize=5.8)

    w = 0.16
    s_span = [pm["v4_headline"]["models"][s]["s_span_auroc"] for s, _ in avail]
    b2_m = [pm["v4_headline"]["models"][s]["b2_se_mean"] for s, _ in avail]
    b3_a = [pm["v4_headline"]["models"][s]["b3_p_conflict_auroc"] for s, _ in avail]
    b4_m = [pm["v4_headline"]["models"][s]["b4_within_L_mean"] for s, _ in avail]
    b4_zs = [pm["v4_headline"]["models"][s]["b4_zs_eng_to_non_eng_mean"] for s, _ in avail]

    ax2.bar(x - 2 * w, s_span, width=w, label=r"$S_{\mathrm{span}}$", color=OKABE_ITO[0])
    ax2.bar(x - w, b2_m, width=w, label=r"$B_2$ Sem. Ent.", color=OKABE_ITO[4])
    ax2.bar(x, b3_a, width=w, label=r"$B_3$ P(Conflict)", color=OKABE_ITO[3])
    ax2.bar(x + w, b4_m, width=w, label=r"$B_4$ Within-CV", color=OKABE_ITO[2])
    ax2.bar(x + 2 * w, b4_zs, width=w, label=r"$B_4$ Zero-Shot", color=OKABE_ITO[5])
    ax2.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=24, ha="right")
    ax2.set_ylabel("AUROC")
    ax2.set_ylim(0.30, 1.05)
    ax2.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax2.set_title("(b) Black-Box UQ vs. Prefill Probes", pad=38)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_headline_gap.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Adversarial Controls (Logit-Contrastive B4 + LORO) & Logit Lens
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6))
    w2 = 0.19
    raw_ca = [pm["v4_controls_loro_b3"]["models"][s]["b4_variants"]["raw_logit_oof80"]["L"]["AUROC_TrueC1_vs_ControlA"] for s, _ in avail]
    con_ca = [pm["v4_controls_loro_b3"]["models"][s]["b4_variants"]["contrastive_logit_oof80"]["L"]["AUROC_TrueC1_vs_ControlA"] for s, _ in avail]
    con_cb = [pm["v4_controls_loro_b3"]["models"][s]["b4_variants"]["contrastive_logit_oof80"]["L"]["AUROC_ControlB_z"] for s, _ in avail]
    loro_id = [pm["v4_controls_loro_b3"]["models"][s]["loro_6rel"]["L"]["contrastive_id_mean"] for s, _ in avail]

    ax1.bar(x - 1.5 * w2, raw_ca, width=w2, label="Raw B4 vs Ctrl A", color=OKABE_ITO[4])
    ax1.bar(x - 0.5 * w2, con_ca, width=w2, label="Logit-Con B4 vs Ctrl A", color=OKABE_ITO[2])
    ax1.bar(x + 0.5 * w2, con_cb, width=w2, label="Logit-Con B4 Ctrl B", color=OKABE_ITO[0])
    ax1.bar(x + 1.5 * w2, loro_id, width=w2, label="LORO 6-Rel ID", color=OKABE_ITO[3])
    ax1.axhline(0.90, ls=":", lw=0.9, color="black")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right")
    ax1.set_ylabel("AUROC")
    ax1.set_ylim(0.45, 1.05)
    ax1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax1.set_title("(a) Controls A/B & LORO Generalization", pad=38)

    for idx_m, (slug, lbl) in enumerate(avail):
        ll_p = (
            Path(f"outputs/v4/logit_lens/{slug}_logit_lens.json")
            if Path(f"outputs/v4/logit_lens/{slug}_logit_lens.json").exists()
            else Path(f"outputs/v3/logit_lens/{slug}_logit_lens.json")
        )
        if not ll_p.exists():
            continue
        ll = json.loads(ll_p.read_text())
        c1_p = np.array(ll["layerwise_c1_conflict_prob"], dtype=np.float64)
        c0_p = np.array(ll["layerwise_c0_conflict_prob"], dtype=np.float64)
        depth = np.linspace(0.0, 1.0, len(c1_p))
        ax2.plot(depth, (c1_p - c0_p) * 1000.0, color=OKABE_ITO[idx_m % len(OKABE_ITO)], lw=1.4, label=lbl)
    ax2.axhline(0.0, ls="--", lw=0.7, color="gray")
    ax2.set_xlabel("Normalized Layer Depth (l / L)")
    ax2.set_ylabel(r"$\Delta P(\mathrm{conflict})$ ($\times 10^{-3}$)")
    ax2.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
    ax2.set_title("(b) Layerwise Conflict Promotion (Logit Lens)", pad=38)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_controls_logit_lens.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Causal Interventions (Plain CoT / <think> + Single vs Multi-Layer Steering)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6))
    w3 = 0.19
    orig_r = [pm["v4_causal"]["models"][s]["wrapper"]["orig_48"]["c1_report_rate"] * 100.0 for s, _ in avail]
    neut_r = [pm["v4_causal"]["models"][s]["wrapper"]["neutral_128"]["c1_report_rate"] * 100.0 for s, _ in avail]
    exp_r = [pm["v4_causal"]["models"][s]["wrapper"]["explicit_verify_128"]["c1_report_rate"] * 100.0 for s, _ in avail]
    cot_r = [pm["v4_causal"]["models"][s]["cot"]["c1_report_rate"] * 100.0 for s, _ in avail]
    ax1.bar(x - 1.5 * w3, orig_r, width=w3, label="Orig (48)", color="0.65")
    ax1.bar(x - 0.5 * w3, neut_r, width=w3, label="Neutral (128)", color=OKABE_ITO[5])
    ax1.bar(x + 0.5 * w3, exp_r, width=w3, label="Explicit Verify", color=OKABE_ITO[4])
    ax1.bar(x + 1.5 * w3, cot_r, width=w3, label="CoT / <think> (overall)", color=OKABE_ITO[2])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right")
    ax1.set_ylabel("c=1 Conflict Reporting (%)")
    ax1.set_ylim(0, 108)
    ax1.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax1.set_title("(a) Wrapper & Reasoning Interventions", pad=38)

    base300 = [pm["v4_causal"]["models"][s]["single_layer_steering"]["test_summary"].get("baseline_0", {}).get("c1_report_rate", 0.0) * 100.0 for s, _ in avail]
    pos_st = [pm["v4_causal"]["models"][s]["single_layer_steering"]["test_summary"].get("pos_steer", {}).get("c1_report_rate", 0.0) * 100.0 for s, _ in avail]
    orth_st = [pm["v4_causal"]["models"][s]["single_layer_steering"]["test_summary"].get("rand_orth", {}).get("c1_report_rate", 0.0) * 100.0 for s, _ in avail]
    ml_st = [
        (pm["v4_causal"]["models"][s]["multilayer_steering"]["test_summary"]["multilayer_pos"]["c1_report_rate"] * 100.0)
        if pm["v4_causal"]["models"][s].get("multilayer_steering")
        else np.nan
        for s, _ in avail
    ]
    ax2.bar(x - 1.5 * w3, base300, width=w3, label="Base-300", color="0.65")
    ax2.bar(x - 0.5 * w3, orth_st, width=w3, label="Rand-Orth", color=OKABE_ITO[4])
    ax2.bar(x + 0.5 * w3, pos_st, width=w3, label="Single +Steer", color=OKABE_ITO[0])
    ml_valid_x = [xi for xi, v in zip(x, ml_st) if not np.isnan(v)]
    ml_valid_y = [v for v in ml_st if not np.isnan(v)]
    if ml_valid_x:
        ax2.bar(np.array(ml_valid_x) + 1.5 * w3, ml_valid_y, width=w3, label="Multi-Layer +Steer", color=OKABE_ITO[2])
    for xi, (slug, _), v in zip(x, avail, ml_st):
        if slug == "gemma3_4b" and (not np.isnan(v)) and v == 0.0:
            ax2.text(xi + 1.5 * w3, 2.5, "×", ha="center", va="bottom", fontsize=9, fontweight="bold", color=OKABE_ITO[1])
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=24, ha="right")
    ax2.set_ylabel("Test-300 c=1 Reporting (%)")
    ax2.set_ylim(0, 108)
    ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax2.set_title("(b) Single- vs. Multi-Layer Activation Steering", pad=38)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_causal_interventions.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Conformal Frontier, Dual Small-n (Worst-CBR + Coverage), and Few-Shot OOD
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(7.8, 6.2))

    # (a) ID Risk-Coverage Frontier (Qwen3-8B S_span)
    ex_sw = pm["v2_id_summary"]["qwen3_8b"]["exchangeable_unit_eval"]["alpha_sweep"]
    ax1.plot([r["global_cov"] * 100 for r in ex_sw], [r["global_worst_cbr"] for r in ex_sw], "o--", color="0.55", ms=4, label="Global CRC")
    ax1.plot([r["clustered_cp_cov"] * 100 for r in ex_sw], [r["clustered_cp_worst_cbr"] for r in ex_sw], "^:", color=OKABE_ITO[4], ms=4, label="Clustered CP")
    ax1.plot([r["shrinkage_ms_cca_cov"] * 100 for r in ex_sw], [r["shrinkage_ms_cca_worst_cbr"] for r in ex_sw], "s-", color=OKABE_ITO[0], ms=4, label="Shrinkage MS-CCA")
    ax1.axhline(0.05, ls="--", lw=0.8, color="black")
    ax1.set_xlabel("Non-Conflict Coverage (%)")
    ax1.set_ylabel("Worst-Language CBR")
    ax1.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
    ax1.set_title(r"(a) ID Risk-Coverage (Qwen3-8B, $S_{\mathrm{span}}$)", pad=28)

    # (b) Dual Small-n Curve (Worst-CBR + Coverage explicitly shown)
    sn_pts = pm["v4_small_n_dual"]["qwen3_8b"]
    ns_sn = [r["n_L_1"] for r in sn_pts]
    l1, = ax2.plot(ns_sn, [r["unpooled_cov"] * 100 for r in sn_pts], "o--", color=OKABE_ITO[1], ms=4, label="Unpooled Cov (%)")
    l2, = ax2.plot(ns_sn, [r["shrinkage_cov"] * 100 for r in sn_pts], "s-", color=OKABE_ITO[0], ms=4, label="Shrinkage Cov (%)")
    ax2.set_xlabel(r"Per-Language Calibration $n_{L,1}$")
    ax2.set_ylabel("Non-Conflict Coverage (%)", color=OKABE_ITO[0])
    ax2.set_ylim(-5, 108)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3, = ax2_r.plot(ns_sn, [r["unpooled_worst_cbr"] for r in sn_pts], "x:", color=OKABE_ITO[4], ms=4.5, label="Unpooled Worst-CBR")
    l4, = ax2_r.plot(ns_sn, [r["shrinkage_worst_cbr"] for r in sn_pts], "d-", color=OKABE_ITO[2], ms=4, label="Shrinkage Worst-CBR")
    ax2_r.axhline(0.05, ls="--", lw=0.8, color="black")
    ax2_r.set_ylabel("Worst-Language CBR", color=OKABE_ITO[2])
    ax2_r.set_ylim(-0.01, 0.22)
    lines = [l1, l2, l3, l4]
    ax2.legend(lines, [ln.get_label() for ln in lines], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
    ax2.set_title(r"(b) Small-$n$ Coverage & Worst-CBR (Qwen3-8B, $B_4$, $\alpha=0.05$)", pad=38)

    # (c) Few-shot OOD-1 Recovery (n_target = 10)
    zs_o1 = [pm["v4_ood_fewshot"]["models"][s]["contrastive_logit_oof80"]["L"]["ood1"]["zero_shot_id"]["worst_cbr"] for s, _ in avail]
    fs10_o1_cbr = [pm["v4_ood_fewshot"]["models"][s]["contrastive_logit_oof80"]["L"]["ood1"]["few_shot"]["n_10"]["shrinkage_ms_cca"]["worst_cbr_mean"] for s, _ in avail]
    ax3.bar(x - 0.18, zs_o1, width=0.34, label="Zero-Shot ID Thr.", color=OKABE_ITO[4])
    ax3.bar(x + 0.18, fs10_o1_cbr, width=0.34, label="10-Shot Shrinkage MS-CCA", color=OKABE_ITO[2])
    ax3.axhline(0.05, ls="--", lw=0.8, color="black")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=22, ha="right")
    ax3.set_ylabel("Worst-Language CBR")
    ax3.set_ylim(0, 0.55)
    ax3.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
    ax3.set_title("(c) OOD-1 (Wikinews) 10-Entity Adaptation", pad=28)

    # (d) Few-shot Clean OOD-2 Recovery (n_target = 10)
    zs_o2 = [pm["v4_ood_fewshot"]["models"][s]["contrastive_logit_oof80"]["L"]["ood2_clean"]["zero_shot_id"]["worst_cbr"] for s, _ in avail]
    fs10_o2_cbr = [pm["v4_ood_fewshot"]["models"][s]["contrastive_logit_oof80"]["L"]["ood2_clean"]["few_shot"]["n_10"]["shrinkage_ms_cca"]["worst_cbr_mean"] for s, _ in avail]
    ax4.bar(x - 0.18, zs_o2, width=0.34, label="Zero-Shot ID Thr.", color=OKABE_ITO[1])
    ax4.bar(x + 0.18, fs10_o2_cbr, width=0.34, label="10-Shot Shrinkage MS-CCA", color=OKABE_ITO[0])
    ax4.axhline(0.05, ls="--", lw=0.8, color="black")
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, rotation=22, ha="right")
    ax4.set_ylabel("Worst-Language CBR")
    ax4.set_ylim(0, 1.05)
    ax4.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax4.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
    ax4.set_title("(d) Clean OOD-2 (FLORES+ dev) 10-Entity Adaptation", pad=28)

    fig.tight_layout(h_pad=2.4)
    fig.savefig(fig_dir / "fig4_conformal_ood_fewshot.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 5 (V5): Multi-Depth [L/2, L] Equalizer & Clean OOD-2 XFit Head Adaptation
    md_models = pm.get("v5_multidepth", {}).get("models", {})
    ad_models = pm.get("v5_ood2_adaptation", {}).get("models", {})
    if md_models and ad_models:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.5))
        w5 = 0.25
        loro_mid = [md_models[s]["representations"]["L_over_2"]["loro_6rel"]["contrastive_id_mean"] for s, _ in avail if s in md_models]
        loro_last = [md_models[s]["representations"]["L"]["loro_6rel"]["contrastive_id_mean"] for s, _ in avail if s in md_models]
        loro_mul = [md_models[s]["representations"]["multi_L2_L"]["loro_6rel"]["contrastive_id_mean"] for s, _ in avail if s in md_models]
        x5 = np.arange(len(loro_mul))
        lbl5 = [lbl for s, lbl in avail if s in md_models]

        ax1.bar(x5 - w5, loro_mid, width=w5, label=r"$L/2$ Only", color=OKABE_ITO[4])
        ax1.bar(x5, loro_last, width=w5, label=r"$L$ Only", color=OKABE_ITO[5])
        ax1.bar(x5 + w5, loro_mul, width=w5, label=r"Multi-Depth $[L/2, L]$", color=OKABE_ITO[2])
        ax1.axhline(0.90, ls=":", lw=0.9, color="black")
        ax1.set_xticks(x5)
        ax1.set_xticklabels(lbl5, rotation=24, ha="right")
        ax1.set_ylabel("6-Rel LORO AUROC")
        ax1.set_ylim(0.55, 1.04)
        ax1.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.8)
        ax1.set_title("(a) Multi-Depth [L/2, L] Cross-Relation Equalizer", pad=32)

        fr_auc = [ad_models[s]["ood2_clean"]["alpha_005"]["k_ent_10"]["frozen_shrinkage"]["auroc_mean"] for s, _ in avail if s in ad_models]
        xf_auc = [ad_models[s]["ood2_clean"]["alpha_005"]["k_ent_10"]["xfit_adapted_shrinkage"]["auroc_mean"] for s, _ in avail if s in ad_models]
        xf_cov10 = [ad_models[s]["ood2_clean"]["alpha_010"]["k_ent_10"]["xfit_adapted_shrinkage"]["cov_mean"] for s, _ in avail if s in ad_models]
        ax2.bar(x5 - w5, fr_auc, width=w5, label="Frozen [L/2, L] AUC", color="0.65")
        ax2.bar(x5, xf_auc, width=w5, label="XFit Adapted AUC", color=OKABE_ITO[0])
        ax2.bar(x5 + w5, xf_cov10, width=w5, label=r"XFit Cov@0.10", color=OKABE_ITO[1])
        ax2.set_xticks(x5)
        ax2.set_xticklabels(lbl5, rotation=24, ha="right")
        ax2.set_ylabel("AUROC / Non-Conflict Coverage")
        ax2.set_ylim(0.0, 1.04)
        ax2.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.8)
        ax2.set_title("(b) Clean OOD-2 Few-Shot Adaptation (k=10)", pad=36)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_v5_multidepth_adaptation.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Saved clean V4/V5 vector PDF figures -> {fig_dir}")


if __name__ == "__main__":
    main()
