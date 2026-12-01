"""Stage 6: Generate 4 publication-grade Okabe-Ito vector PDF figures in paper_v3/figures/."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
MODELS = [
    ("qwen3_4b", "Qwen3-4B"),
    ("qwen3_8b", "Qwen3-8B"),
    ("gemma3_4b", "Gemma3-4B"),
    ("llama3_2_3b", "Llama3.2-3B"),
    ("ministral_8b", "Ministral-8B"),
]


def main() -> None:
    pm = json.loads(Path("outputs/v3/paper_metrics.json").read_text())
    fig_dir = Path("paper_v3/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    use_con = pm["decision_log"]["stage1_branch"] == "FALLBACK_CONTRASTIVE_B4"
    pmode = "contrastive_b4" if use_con else "raw_b4"

    # Fig 1: Headline Gap (Surface Reporting vs S_span vs B2 vs B3 vs B4 Probes, AUROC strictly capped at [0.45, 1.02])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.0, 1.6]})
    x = np.arange(len(MODELS))
    labels = [lbl for _, lbl in MODELS]
    rep = [pm["v2_id_summary"][s]["greedy_truncation_audit"]["eval_c1_conflict_report_rate"] * 100.0 for s, _ in MODELS]
    ax1.bar(x, rep, color=OKABE_ITO[1], width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylabel("Surface Reporting (%)")
    ax1.set_title("(a) $c=1$ Surface Verbalization")
    ax1.set_ylim(0, 105)
    for i, v in enumerate(rep):
        ax1.text(i, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)

    w = 0.16
    s_span = [pm["v2_id_summary"][s]["canonical_heldout_eval"]["auroc"] for s, _ in MODELS]
    b2_m = [pm["stage4_multiseed_w1"]["b2_multiseed_5"][s]["mean"] for s, _ in MODELS]
    b3_a = [pm["v2_id_summary"][s]["sota_uq_baselines"].get("B3_verbalized_p_conflict", {}).get("auroc", 0.5) for s, _ in MODELS]
    b4_m = [pm["stage4_multiseed_w1"]["b4_multiseed_5"][s]["within_cv_L_mean"] for s, _ in MODELS]
    b4_zs = [pm["v2_id_summary"][s]["sota_uq_baselines"]["B4_linear_probes"]["layers"]["L"]["zero_shot_mean_auroc"] for s, _ in MODELS]

    ax2.bar(x - 2 * w, s_span, width=w, label=r"$S_{\mathrm{span}}$", color=OKABE_ITO[0])
    ax2.bar(x - w, b2_m, width=w, label=r"$B_2$ Sem. Ent.", color=OKABE_ITO[4])
    ax2.bar(x, b3_a, width=w, label=r"$B_3$ $P$(Conflict)", color=OKABE_ITO[3])
    ax2.bar(x + w, b4_m, width=w, label=r"$B_4$ Within-Lang", color=OKABE_ITO[2])
    ax2.bar(x + 2 * w, b4_zs, width=w, label=r"$B_4$ Zero-Shot", color=OKABE_ITO[5])
    ax2.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=22, ha="right")
    ax2.set_ylabel("AUROC")
    ax2.set_ylim(0.45, 1.02)
    ax2.set_title("(b) Internal vs. Black-Box Conflict Detection")
    ax2.legend(ncol=2, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_headline_gap.pdf", dpi=300)
    plt.close(fig)

    # Fig 2: Adversarial Controls (Control A & B) + Layerwise Logit Lens Depth Profile
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w2 = 0.24
    raw_ca = [pm["stage1_controls"]["models"][s]["regimes"]["split_cal_40_40"]["L"]["AUROC_TrueC1_vs_ControlA"] for s, _ in MODELS]
    raw_cb = [pm["stage1_controls"]["models"][s]["regimes"]["split_cal_40_40"]["L"]["AUROC_ControlB_z"] for s, _ in MODELS]
    ax1.bar(x - w2 / 2, raw_ca, width=w2, label="Raw $B_4$: $c=1$ vs Ctrl A", color=OKABE_ITO[0])
    ax1.bar(x + w2 / 2, raw_cb, width=w2, label="Raw $B_4$: Ctrl B", color=OKABE_ITO[4])
    if use_con:
        con_ca = [pm["stage1_controls"]["contrastive_b4"][s]["split_cal_40_40"]["L"]["AUROC_TrueC1_vs_ControlA"] for s, _ in MODELS]
        ax1.plot(x, con_ca, "D-", color=OKABE_ITO[2], ms=4.5, label="Contrastive $B_4$ vs Ctrl A")
    ax1.axhline(0.90, ls=":", lw=0.9, color="black")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylabel("AUROC")
    ax1.set_ylim(0.45, 1.02)
    ax1.set_title("(a) Adversarial Controls A & B")
    ax1.legend(frameon=False, loc="lower left")

    ll_dir = Path("outputs/v3/logit_lens")
    for idx_m, (slug, lbl) in enumerate(MODELS):
        ll = json.loads((ll_dir / f"{slug}_logit_lens.json").read_text())
        c1_p = np.array(ll["layerwise_c1_conflict_prob"], dtype=np.float64)
        c0_p = np.array(ll["layerwise_c0_conflict_prob"], dtype=np.float64)
        depth = np.linspace(0.0, 1.0, len(c1_p))
        ax2.plot(depth, (c1_p - c0_p) * 1000.0, color=OKABE_ITO[idx_m], lw=1.4, label=lbl)
    ax2.axhline(0.0, ls="--", lw=0.7, color="gray")
    ax2.set_xlabel("Normalized Layer Depth ($l / L$)")
    ax2.set_ylabel(r"$\Delta P(\mathrm{conflict})$ ($\times 10^{-3}$)")
    ax2.set_title("(b) Logit Lens Conflict Probability Gap")
    ax2.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_controls_logit_lens.pdf", dpi=300)
    plt.close(fig)

    # Fig 3: Causal Interventions (3A/3B bars + 3C Steering Pareto Curve)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w3 = 0.19
    orig_r = [pm["stage3_causal"]["models"][s]["stage3a_wrapper"]["orig_48"]["c1_report_rate"] * 100.0 for s, _ in MODELS]
    neut_r = [pm["stage3_causal"]["models"][s]["stage3a_wrapper"]["neutral_128"]["c1_report_rate"] * 100.0 for s, _ in MODELS]
    exp_r = [pm["stage3_causal"]["models"][s]["stage3a_wrapper"]["explicit_verify_128"]["c1_report_rate"] * 100.0 for s, _ in MODELS]
    cot_r = [pm["stage3_causal"]["models"][s]["stage3b_cot"]["cot_c1_report_rate"] * 100.0 for s, _ in MODELS]
    ax1.bar(x - 1.5 * w3, orig_r, width=w3, label="Orig (48)", color="0.65")
    ax1.bar(x - 0.5 * w3, neut_r, width=w3, label="Neutral (128)", color=OKABE_ITO[5])
    ax1.bar(x + 0.5 * w3, exp_r, width=w3, label="Explicit Verify", color=OKABE_ITO[4])
    ax1.bar(x + 1.5 * w3, cot_r, width=w3, label=r"CoT / \texttt{<think>}", color=OKABE_ITO[2])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right")
    ax1.set_ylabel("Conflict Reporting (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) Wrapper & Reasoning Interventions")
    ax1.legend(frameon=False, ncol=2, loc="upper right")

    for idx_m, (slug, lbl) in enumerate(MODELS):
        sw = pm["stage3_causal"]["models"][slug]["stage3c_steering"]["val_sweep"]
        pcts = [r["pct"] * 100.0 for r in sw]
        reps = [r["c1_report_rate"] * 100.0 for r in sw]
        ax2.plot(pcts, reps, "o-", ms=3.5, lw=1.3, color=OKABE_ITO[idx_m], label=lbl)
    ax2.set_xlabel(r"Steering Magnitude $\lambda$ (% of $\|h_{l^*}\|_2$)")
    ax2.set_ylabel(r"Validation $c=1$ Reporting (%)")
    ax2.set_ylim(-2, 105)
    ax2.set_title("(b) Activation Steering Dose-Response")
    ax2.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_causal_interventions.pdf", dpi=300)
    plt.close(fig)

    # Fig 4: 2x2 Conformal Frontier, Small-n Collapse Prevention, OOD + D0 Recal, & 4-Bit Drift
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(7.2, 4.7))

    # (a) ID Risk-Coverage Frontier (Qwen3-8B exchangeable)
    ex_sw = pm["v2_id_summary"]["qwen3_8b"]["exchangeable_unit_eval"]["alpha_sweep"]
    ax1.plot([r["global_cov"] * 100 for r in ex_sw], [r["global_worst_cbr"] for r in ex_sw], "o--", color="0.55", ms=4, label="Global Split CRC")
    ax1.plot([r["clustered_cp_cov"] * 100 for r in ex_sw], [r["clustered_cp_worst_cbr"] for r in ex_sw], "^:", color=OKABE_ITO[4], ms=4, label="Clustered CP")
    ax1.plot([r["shrinkage_ms_cca_cov"] * 100 for r in ex_sw], [r["shrinkage_ms_cca_worst_cbr"] for r in ex_sw], "s-", color=OKABE_ITO[0], ms=4, label="Adaptive Shrinkage MS-CCA")
    ax1.axhline(0.05, ls="--", lw=0.8, color="black")
    ax1.set_xlabel("Non-Conflict Coverage (%)")
    ax1.set_ylabel("Worst-Language CBR")
    ax1.set_title("(a) ID Risk-Coverage Frontier (Qwen3-8B)")
    ax1.legend(frameon=False, loc="upper left", fontsize=7)

    # (b) Small-n Collapse Prevention + W1 vs Uniform regime
    sn05 = pm["v2_id_summary"]["qwen3_8b"]["small_n_learning_curve"]["alpha_0.05"]
    ns_sn = [r["n_L_cal"] for r in sn05]
    cov_unp = [r["unpooled_exact"]["non_conflict_cov"] * 100 for r in sn05]
    cov_shr = [r["shrinkage_ms_cca"]["non_conflict_cov"] * 100 for r in sn05]
    cov_w1 = [r["w1_sim_shrinkage"]["non_conflict_cov"] * 100 for r in sn05]
    ax2.plot(ns_sn, cov_unp, "o--", color=OKABE_ITO[1], ms=4, label=r"Unpooled ($+\infty$ collapse $\leq 15$)")
    ax2.plot(ns_sn, cov_shr, "s-", color=OKABE_ITO[0], ms=4, label=r"Adaptive Shrinkage ($\gamma=0$)")
    ax2.plot(ns_sn, cov_w1, "d:", color=OKABE_ITO[2], ms=3.5, label=r"$W_1$ Weighted ($\gamma=1$)")
    ax2.set_xlabel(r"Per-Language Calibration $n_{L,1}$")
    ax2.set_ylabel("Non-Conflict Coverage (%)")
    ax2.set_title(r"(b) Small-$n$ Collapse Prevention ($\alpha=0.05$)")
    ax2.legend(frameon=False, loc="lower right", fontsize=7)

    # (c) OOD-1 & Clean OOD-2 before vs after D0 Recalibration
    zs_o1 = [pm["stage2_ood"]["models"][s]["pccp_hidden_ood"][pmode]["split_cal_40_40"]["L"]["ood1"]["zero_shot_a005"]["worst_cbr"] for s, _ in MODELS]
    rc_o1 = [pm["stage2_ood"]["models"][s]["pccp_hidden_ood"][pmode]["split_cal_40_40"]["L"]["ood1"]["d0_recal_a005"]["worst_cbr"] for s, _ in MODELS]
    zs_o2 = [pm["stage2_ood"]["models"][s]["pccp_hidden_ood"][pmode]["split_cal_40_40"]["L"]["ood2_clean"]["zero_shot_a005"]["worst_cbr"] for s, _ in MODELS]
    rc_o2 = [pm["stage2_ood"]["models"][s]["pccp_hidden_ood"][pmode]["split_cal_40_40"]["L"]["ood2_clean"]["d0_recal_a005"]["worst_cbr"] for s, _ in MODELS]
    ax3.bar(x - 1.5 * w3, zs_o1, width=w3, label="OOD-1 ZS", color=OKABE_ITO[0])
    ax3.bar(x - 0.5 * w3, rc_o1, width=w3, label=r"OOD-1 $\mathcal{D}_0$-Recal", color=OKABE_ITO[1])
    ax3.bar(x + 0.5 * w3, zs_o2, width=w3, label="OOD-2 ZS", color=OKABE_ITO[2])
    ax3.bar(x + 1.5 * w3, rc_o2, width=w3, label=r"OOD-2 $\mathcal{D}_0$-Recal", color=OKABE_ITO[3])
    ax3.axhline(0.05, ls="--", lw=0.8, color="black")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=20, ha="right")
    ax3.set_ylabel("Worst-Language CBR")
    ax3.set_ylim(0, 1.08)
    ax3.set_title(r"(c) OOD Transfer & $\mathcal{D}_0$ Recalibration")
    ax3.legend(frameon=False, ncol=2, loc="upper left", fontsize=6.5)

    # (d) 4-Bit Quantization Drift (BF16 vs 4-bit on Llama-3.2-3B & Qwen3-4B)
    a11 = pm["a11_quantization"]
    q_labels = ["Llama3.2\n$S_{\\mathrm{span}}$", "Llama3.2\n$S_{\\mathrm{seq}}$", "Qwen3-4B\n$S_{\\mathrm{span}}$", "Qwen3-4B\n$S_{\\mathrm{seq}}$"]
    bf16_vals = [
        a11["llama3_2_3b"]["bf16"]["s_span"]["auroc"],
        a11["llama3_2_3b"]["bf16"]["s_seq"]["auroc"],
        a11["qwen3_4b"]["bf16"]["s_span"]["auroc"],
        a11["qwen3_4b"]["bf16"]["s_seq"]["auroc"],
    ]
    q4_vals = [
        a11["llama3_2_3b"]["mlx_4bit"]["s_span"]["auroc"],
        a11["llama3_2_3b"]["mlx_4bit"]["s_seq"]["auroc"],
        a11["qwen3_4b"]["mlx_4bit"]["s_span"]["auroc"],
        a11["qwen3_4b"]["mlx_4bit"]["s_seq"]["auroc"],
    ]
    xq = np.arange(4)
    ax4.bar(xq - 0.18, bf16_vals, width=0.35, label="BF16", color=OKABE_ITO[0])
    ax4.bar(xq + 0.18, q4_vals, width=0.35, label="4-Bit Quantized", color=OKABE_ITO[4])
    ax4.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax4.set_xticks(xq)
    ax4.set_xticklabels(q_labels)
    ax4.set_ylabel("AUROC")
    ax4.set_ylim(0.45, 0.75)
    ax4.set_title("(d) Post-Training 4-Bit Quantization Drift")
    ax4.legend(frameon=False, loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_conformal_ood_quant.pdf", dpi=300)
    plt.close(fig)
    print(f"Saved 4 vector PDF figures -> {fig_dir}")


if __name__ == "__main__":
    main()
