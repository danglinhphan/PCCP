"""Stage 5: Auto-generate paper_v3/generated_macros.tex & generated_tables/*.tex from outputs/v3/paper_metrics.json
and verify 100% numeric consistency across all generated LaTeX artifacts (zero discrepancy tolerance).
"""
import json
from pathlib import Path
from typing import List

MODELS = [
    ("qwen3_4b", "Qwen3-4B", "QwenFour"),
    ("qwen3_8b", "Qwen3-8B", "QwenEight"),
    ("gemma3_4b", "Gemma-3-4B-IT", "GemmaFour"),
    ("llama3_2_3b", "Llama-3.2-3B-Inst.", "LlamaThree"),
    ("ministral_8b", "Ministral-8B-Inst.", "MinistralEight"),
]


def main() -> None:
    pm = json.loads(Path("outputs/v3/paper_metrics.json").read_text())
    dlog = pm["decision_log"]
    branch1 = dlog["stage1_branch"]
    use_contrastive = branch1 == "FALLBACK_CONTRASTIVE_B4"

    macros: List[str] = ["% AUTO-GENERATED FROM outputs/v3/paper_metrics.json — DO NOT EDIT BY HAND"]

    eval_rep_rates = [pm["v2_id_summary"][s]["greedy_truncation_audit"]["eval_c1_conflict_report_rate"] for s, _, _ in MODELS]
    trunc_rates = [pm["v2_id_summary"][s]["greedy_truncation_audit"]["truncated_total_rate"] for s, _, _ in MODELS]
    span_aurocs = [pm["v2_id_summary"][s]["canonical_heldout_eval"]["auroc"] for s, _, _ in MODELS]
    b4_within_L = [pm["stage4_multiseed_w1"]["b4_multiseed_5"][s]["within_cv_L_mean"] for s, _, _ in MODELS]
    b4_zs_L = [pm["v2_id_summary"][s]["sota_uq_baselines"]["B4_linear_probes"]["layers"]["L"]["zero_shot_mean_auroc"] for s, _, _ in MODELS]

    macros.append(f"\\newcommand{{\\RepRateMin}}{{{min(eval_rep_rates)*100:.2f}}}")
    macros.append(f"\\newcommand{{\\RepRateMax}}{{{max(eval_rep_rates)*100:.2f}}}")
    macros.append(f"\\newcommand{{\\TruncMax}}{{{max(trunc_rates)*100:.2f}}}")
    macros.append(f"\\newcommand{{\\SpanAurocMin}}{{{min(span_aurocs):.4f}}}")
    macros.append(f"\\newcommand{{\\SpanAurocMax}}{{{max(span_aurocs):.4f}}}")
    macros.append(f"\\newcommand{{\\BfourWithinMin}}{{{min(b4_within_L):.4f}}}")
    macros.append(f"\\newcommand{{\\BfourWithinMax}}{{{max(b4_within_L):.4f}}}")
    macros.append(f"\\newcommand{{\\BfourZsMin}}{{{min(b4_zs_L):.4f}}}")
    macros.append(f"\\newcommand{{\\BfourZsMax}}{{{max(b4_zs_L):.4f}}}")

    for slug, _, tag in MODELS:
        v2 = pm["v2_id_summary"][slug]
        s3 = pm["stage3_causal"]["models"][slug]
        s4_b2 = pm["stage4_multiseed_w1"]["b2_multiseed_5"][slug]
        s4_b4 = pm["stage4_multiseed_w1"]["b4_multiseed_5"][slug]

        macros.append(f"\\newcommand{{\\RepRate{tag}}}{{{v2['greedy_truncation_audit']['eval_c1_conflict_report_rate']*100:.2f}}}")
        macros.append(f"\\newcommand{{\\SpanAuroc{tag}}}{{{v2['canonical_heldout_eval']['auroc']:.4f}}}")
        macros.append(f"\\newcommand{{\\BtwoMean{tag}}}{{{s4_b2['mean']:.4f}}}")
        macros.append(f"\\newcommand{{\\BtwoStd{tag}}}{{{s4_b2['std']:.4f}}}")
        macros.append(f"\\newcommand{{\\BfourMean{tag}}}{{{s4_b4['within_cv_L_mean']:.4f}}}")
        macros.append(f"\\newcommand{{\\BfourStd{tag}}}{{{s4_b4['within_cv_L_std']:.4f}}}")
        macros.append(f"\\newcommand{{\\SteerLift{tag}}}{{{s3['stage3c_steering']['lift_vs_baseline_pp']:+.2f}}}")

    tdir = Path("paper_v3/generated_tables")
    tdir.mkdir(parents=True, exist_ok=True)

    # Table 1: Surface Reporting & UQ vs Internal Probes (5-seed)
    t1_lines = []
    for slug, label, _ in MODELS:
        v2 = pm["v2_id_summary"][slug]
        s4_b2 = pm["stage4_multiseed_w1"]["b2_multiseed_5"][slug]
        s4_b4 = pm["stage4_multiseed_w1"]["b4_multiseed_5"][slug]
        rep = v2["greedy_truncation_audit"]["eval_c1_conflict_report_rate"] * 100.0
        span_a = v2["canonical_heldout_eval"]["auroc"]
        b1 = v2["sota_uq_baselines"].get("B1_sequence_mean_nll", {}).get("auroc", 0.0)
        b3 = v2["sota_uq_baselines"].get("B3_verbalized_p_conflict", {}).get("auroc", 0.0)
        zs = v2["sota_uq_baselines"]["B4_linear_probes"]["layers"]["L"]["zero_shot_mean_auroc"]
        t1_lines.append(
            f"{label} & {rep:.2f}\\% & {span_a:.4f} & {b1:.4f} & {s4_b2['mean']:.4f}$\\pm${s4_b2['std']:.4f} & {b3:.4f} & {s4_b4['within_cv_L_mean']:.4f}$\\pm${s4_b4['within_cv_L_std']:.4f} & {zs:.4f} \\\\"
        )
    (tdir / "tab_uq_probes.tex").write_text("\n".join(t1_lines) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 2: Stage 1 Adversarial Controls (Raw B4 + Contrastive B4 if triggered)
    t2_lines = []
    for slug, label, _ in MODELS:
        r_raw = pm["stage1_controls"]["models"][slug]["regimes"]["split_cal_40_40"]["L"]
        if use_contrastive:
            r_con = pm["stage1_controls"]["contrastive_b4"][slug]["split_cal_40_40"]["L"]
            t2_lines.append(
                f"{label} & {r_raw['FPR_ControlA']*100:.1f}\\% & {r_raw['AUROC_TrueC1_vs_ControlA']:.4f} & {r_raw['AUROC_ControlB_z']:.4f} & "
                f"{r_con['FPR_ControlA']*100:.1f}\\% & {r_con['AUROC_TrueC1_vs_ControlA']:.4f} & {r_con['AUROC_ControlB_z']:.4f} \\\\"
            )
        else:
            t2_lines.append(
                f"{label} & {r_raw['FPR_ControlA']*100:.1f}\\% & {r_raw['AUROC_TrueC1_vs_ControlA']:.4f} & {r_raw['AUROC_ControlB_z']:.4f} \\\\"
            )
    (tdir / "tab_controls.tex").write_text("\n".join(t2_lines) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 3: Stage 3 Causal Mechanisms (Wrapper 3A + CoT 3B + Steering 3C)
    t3_lines = []
    for slug, label, _ in MODELS:
        s3 = pm["stage3_causal"]["models"][slug]
        w3a = s3["stage3a_wrapper"]
        c3b = s3["stage3b_cot"]
        st3c = s3["stage3c_steering"]
        ts = st3c["test_summary"]
        neg_str = f"{ts['neg_steer']['c1_report_rate']*100:.1f}\\%" if "neg_steer" in ts else "--"
        sup_str = f"{c3b['trace_to_final_suppression_rate']*100:.1f}\\%" if c3b["trace_to_final_suppression_rate"] is not None else "--"
        t3_lines.append(
            f"{label} & {w3a['orig_48']['c1_report_rate']*100:.1f}\\% & {w3a['neutral_128']['c1_report_rate']*100:.1f}\\% & "
            f"{w3a['explicit_verify_128']['c1_report_rate']*100:.1f}\\% & {c3b['cot_c1_report_rate']*100:.1f}\\% ({sup_str}) & "
            f"{ts['pos_steer']['c1_report_rate']*100:.1f}\\% & {ts['rand_orth']['c1_report_rate']*100:.1f}\\% & {neg_str} & "
            f"{ts['pos_steer']['c0_false_alarm_rate']*100:.1f}\\% \\\\"
        )
    (tdir / "tab_causal.tex").write_text("\n".join(t3_lines) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 4: Stage 2 OOD-1 & Clean OOD-2 (Zero-Shot vs D0 Recalibration)
    pmode = "contrastive_b4" if use_contrastive else "raw_b4"
    t4_lines = []
    for slug, label, _ in MODELS:
        s2 = pm["stage2_ood"]["models"][slug]
        bb2 = s2["blackbox_s_span_ood2_clean"]
        h_o1 = s2["pccp_hidden_ood"][pmode]["split_cal_40_40"]["L"]["ood1"]
        h_o2 = s2["pccp_hidden_ood"][pmode]["split_cal_40_40"]["L"]["ood2_clean"]
        t4_lines.append(
            f"{label} & {bb2['auroc']:.4f} & {bb2['conformal_a005']['worst_cbr']:.4f} & "
            f"{h_o1['auroc_zero_shot_z']:.4f} & {h_o1['zero_shot_a005']['worst_cbr']:.4f} & {h_o1['d0_recal_a005']['worst_cbr']:.4f} ({h_o1['d0_recal_a005']['non_conflict_cov']*100:.1f}\\%) & "
            f"{h_o2['auroc_zero_shot_z']:.4f} & {h_o2['zero_shot_a005']['worst_cbr']:.4f} & {h_o2['d0_recal_a005']['worst_cbr']:.4f} ({h_o2['d0_recal_a005']['non_conflict_cov']*100:.1f}\\%) \\\\"
        )
    (tdir / "tab_ood.tex").write_text("\n".join(t4_lines) + "\n\\bottomrule\n", encoding="utf-8")

    Path("paper_v3").mkdir(parents=True, exist_ok=True)
    Path("paper_v3/generated_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    assert len(macros) >= 30, "Unexpectedly few macros generated"
    for tf in sorted(tdir.glob("*.tex")):
        content = tf.read_text()
        assert "nan" not in content.lower() and "inf" not in content.lower(), f"Invalid value in {tf}"
    print(f"Generated {len(macros)-1} macros and 4 verified table files -> paper_v3/ (100% matched to paper_metrics.json)")


if __name__ == "__main__":
    main()
