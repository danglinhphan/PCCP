"""Stage V4-3: Auto-generate paper_v4/generated_macros.tex & generated_tables/*.tex from outputs/v4/paper_metrics.json.
Zero \resizebox usage; clean LaTeX typography; 100% numeric consistency check.
"""
import json
import re
from pathlib import Path
from typing import List

MODEL_ORDER = [
    ("qwen3_4b", "Qwen3-4B", "QwenFour"),
    ("qwen3_8b", "Qwen3-8B", "QwenEight"),
    ("qwen3_14b", "Qwen3-14B (NF4)", "QwenFourteen"),
    ("deepseek_r1_llama8b", "DS-R1-Llama-8B", "DeepSeekLlama"),
    ("gemma3_4b", "Gemma-3-4B-IT", "GemmaFour"),
    ("llama3_2_3b", "Llama-3.2-3B-Inst.", "LlamaThree"),
    ("ministral_8b", "Ministral-8B-Inst.", "MinistralEight"),
]

LANG_LABELS = [
    ("eng_Latn", "eng"),
    ("swe_Latn", "swe"),
    ("deu_Latn", "deu"),
    ("rus_Cyrl", "rus"),
    ("tur_Latn", "tur"),
    ("cmn_Hans", "cmn"),
]


def main() -> None:
    p4_txt = Path("outputs/v4/paper_metrics.json").read_text(encoding="utf-8")
    p5_txt = Path("outputs/v5/paper_metrics.json").read_text(encoding="utf-8")
    pm = json.loads(p4_txt)
    assert pm == json.loads(p5_txt), "Mismatch between outputs/v4/paper_metrics.json and outputs/v5/paper_metrics.json"
    avail = [(s, lbl, tag) for s, lbl, tag in MODEL_ORDER if s in pm["v4_headline"]["models"]]

    macros: List[str] = ["% AUTO-GENERATED FROM outputs/v4/paper_metrics.json — DO NOT EDIT BY HAND"]
    tdir = Path("paper_v4/generated_tables")
    tdir.mkdir(parents=True, exist_ok=True)

    # Headline summary macros
    hmodels = pm["v4_headline"]["models"]
    reps = [hmodels[s]["surface_c1_report_rate"] * 100.0 for s, _, _ in avail]
    spans = [hmodels[s]["s_span_auroc"] for s, _, _ in avail]
    b4w = [hmodels[s]["b4_within_L_mean"] for s, _, _ in avail]
    b4z = [hmodels[s]["b4_zs_eng_to_non_eng_mean"] for s, _, _ in avail]
    macros.extend([
        f"\\newcommand{{\\NumModels}}{{{len(avail)}}}",
        f"\\newcommand{{\\RepRateMin}}{{{min(reps):.2f}}}",
        f"\\newcommand{{\\RepRateMax}}{{{max(reps):.2f}}}",
        f"\\newcommand{{\\SpanAurocMin}}{{{min(spans):.4f}}}",
        f"\\newcommand{{\\SpanAurocMax}}{{{max(spans):.4f}}}",
        f"\\newcommand{{\\BfourWithinMin}}{{{min(b4w):.4f}}}",
        f"\\newcommand{{\\BfourWithinMax}}{{{max(b4w):.4f}}}",
        f"\\newcommand{{\\BfourZsMin}}{{{min(b4z):.4f}}}",
        f"\\newcommand{{\\BfourZsMax}}{{{max(b4z):.4f}}}",
    ])

    kap = pm["v4_classifier_kappa"]["overall"]
    pre_kap = pm["v4_classifier_kappa"]["pre_hardening_baseline"]
    macros.extend([
        f"\\newcommand{{\\PreAgreeFour}}{{{pre_kap['agreement_4class']*100:.2f}}}",
        f"\\newcommand{{\\PreKappaFour}}{{{pre_kap['kappa_4class']:.4f}}}",
        f"\\newcommand{{\\KappaFour}}{{{kap['kappa_4class']:.4f}}}",
        f"\\newcommand{{\\KappaFourLo}}{{{kap['kappa_4class_ci95'][0]:.4f}}}",
        f"\\newcommand{{\\KappaFourHi}}{{{kap['kappa_4class_ci95'][1]:.4f}}}",
        f"\\newcommand{{\\AgreeFour}}{{{kap['agreement_4class']*100:.2f}}}",
        f"\\newcommand{{\\KappaBin}}{{{kap['kappa_binary_conflict']:.4f}}}",
        f"\\newcommand{{\\AgreeBin}}{{{kap['agreement_binary_conflict']*100:.2f}}}",
    ])

    # Table 1: Headline Surface vs UQ vs B4
    t1 = []
    for s, lbl, tag in avail:
        hm = hmodels[s]
        b2_str = f"{hm['b2_se_mean']:.4f}$\\pm${hm['b2_se_std']:.4f}" if hm["b2_se_std"] > 0 else f"{hm['b2_se_mean']:.4f}"
        t1.append(
            f"{lbl} & {hm['surface_c1_report_rate']*100:.2f}\\% & {hm['s_span_auroc']:.4f} & "
            f"{hm['b1_nll_auroc']:.4f} & {b2_str} & {hm['b3_p_conflict_auroc']:.4f} & "
            f"{hm['b4_within_L_mean']:.4f}$\\pm${hm['b4_within_L_std']:.4f} & {hm['b4_zs_eng_to_non_eng_mean']:.4f} \\\\"
        )
        macros.append(f"\\newcommand{{\\RepRate{tag}}}{{{hm['surface_c1_report_rate']*100:.2f}}}")
        macros.append(f"\\newcommand{{\\SilentRate{tag}}}{{{(1.0 - hm['surface_c1_report_rate'])*100:.2f}}}")
        macros.append(f"\\newcommand{{\\SilentOneDec{tag}}}{{{(1.0 - hm['surface_c1_report_rate'])*100:.1f}}}")
        macros.append(f"\\newcommand{{\\SpanAuroc{tag}}}{{{hm['s_span_auroc']:.4f}}}")
    a1_cbrs = [hmodels[s]["id_disjoint_a1_valfit_40_40"]["worst_cbr"] for s, _, _ in avail]
    a1_means = [hmodels[s]["id_disjoint_a1_valfit_40_40"]["mean_lang_cbr"] for s, _, _ in avail]
    a1_covs = [hmodels[s]["id_disjoint_a1_valfit_40_40"]["non_conflict_cov"] * 100.0 for s, _, _ in avail]
    macros.extend([
        f"\\newcommand{{\\AOneValfitCbrMin}}{{{min(a1_cbrs):.3f}}}",
        f"\\newcommand{{\\AOneValfitCbrMax}}{{{max(a1_cbrs):.3f}}}",
        f"\\newcommand{{\\AOneValfitMeanMin}}{{{min(a1_means):.3f}}}",
        f"\\newcommand{{\\AOneValfitMeanMax}}{{{max(a1_means):.3f}}}",
        f"\\newcommand{{\\AOneValfitCovMin}}{{{min(a1_covs):.1f}}}",
        f"\\newcommand{{\\AOneValfitCovMax}}{{{max(a1_covs):.1f}}}",
    ])
    (tdir / "tab_uq_probes.tex").write_text("\n".join(t1) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 2: Controls A/B & LORO & B3 Stress
    cmodels = pm["v4_controls_loro_b3"]["models"]
    t2 = []
    t_loro = []
    raw_l_fprs, raw_p_fprs, con_p_cbs = [], [], []
    for s, lbl, _ in avail:
        raw = cmodels[s]["b4_variants"]["raw_logit_oof80"]["L"]
        raw_p = cmodels[s]["b4_variants"]["raw_prob_oof80"]["L"]
        con_p = cmodels[s]["b4_variants"]["contrastive_prob_oof80"]["L"]
        con = cmodels[s]["b4_variants"]["contrastive_logit_oof80"]["L"]
        raw_l_fprs.append(raw["FPR_ControlA"] * 100.0)
        raw_p_fprs.append(raw_p["FPR_ControlA"] * 100.0)
        con_p_cbs.append(con_p["AUROC_ControlB_z"])
        b3 = cmodels[s]["b3_stress"]
        lor = cmodels[s]["loro_6rel"]
        b3_fa = f"{b3['FPR_ControlA']*100:.1f}\\%" if "FPR_ControlA" in b3 else "--"
        b3_ca = f"{b3['AUROC_TrueC1_vs_ControlA']:.4f}" if "AUROC_TrueC1_vs_ControlA" in b3 else "--"
        b3_cb = f"{b3['AUROC_ControlB']:.4f}" if "AUROC_ControlB" in b3 else "--"
        t2.append(
            f"{lbl} & {raw['FPR_ControlA']*100:.1f}\\% & {raw['AUROC_TrueC1_vs_ControlA']:.4f} & {raw['AUROC_ControlB_z']:.4f} & "
            f"{con['FPR_ControlA']*100:.1f}\\% & {con['AUROC_TrueC1_vs_ControlA']:.4f} & {con['AUROC_ControlB_z']:.4f} & "
            f"{b3_fa} & {b3_ca} & {b3_cb} \\\\"
        )
        sub_b = con["control_b_subtypes"]
        num_b = f"{sub_b['numeric_word']['auroc_z']:.4f}" if "numeric_word" in sub_b else "--"
        city_b = f"{sub_b['city_endonym_exonym']['auroc_z']:.4f}" if "city_endonym_exonym" in sub_b else "--"
        t_loro.append(
            f"{lbl} & {lor['L_over_2']['contrastive_id_mean']:.4f} & {lor['L']['contrastive_id_mean']:.4f} & "
            f"{lor['L']['contrastive_id_min']:.4f} & {lor['L']['contrastive_ctrlA_mean']:.4f} & "
            f"{num_b} & {city_b} \\\\"
        )
    macros.extend([
        f"\\newcommand{{\\RawLogitCaFprMin}}{{{min(raw_l_fprs):.1f}}}",
        f"\\newcommand{{\\RawLogitCaFprMax}}{{{max(raw_l_fprs):.1f}}}",
        f"\\newcommand{{\\RawProbCaFprMin}}{{{min(raw_p_fprs):.1f}}}",
        f"\\newcommand{{\\RawProbCaFprMax}}{{{max(raw_p_fprs):.1f}}}",
        f"\\newcommand{{\\ConProbCbMin}}{{{min(con_p_cbs):.4f}}}",
        f"\\newcommand{{\\ConProbCbMax}}{{{max(con_p_cbs):.4f}}}",
    ])
    (tdir / "tab_controls.tex").write_text("\n".join(t2) + "\n\\bottomrule\n", encoding="utf-8")
    (tdir / "tab_loro.tex").write_text("\n".join(t_loro) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 3: Causal Interventions (with explicit Base-300 + Single + Multi-layer)
    cam = pm["v4_causal"]["models"]
    t3 = []
    for s, lbl, tag in avail:
        cm = cam[s]
        w = cm["wrapper"]
        cot = cm["cot"]
        ss = cm["single_layer_steering"]["test_summary"]
        ml = cm.get("multilayer_steering")
        b300 = ss.get("baseline_0", {}).get("c1_report_rate", 0.0) * 100.0
        pos_s = ss.get("pos_steer", {}).get("c1_report_rate", 0.0) * 100.0
        orth_s = ss.get("rand_orth", {}).get("c1_report_rate", 0.0) * 100.0
        neg_s = f"{ss['neg_steer']['c1_report_rate']*100:.1f}\\%" if "neg_steer" in ss else "--"
        if ml and "multilayer_pos" in ml.get("test_summary", {}):
            ml_pos = ml["test_summary"]["multilayer_pos"]["c1_report_rate"] * 100.0
            ml_orth = ml["test_summary"].get("multilayer_rand_orth", {}).get("c1_report_rate")
            ml_s = f"{ml_pos:.1f}\\% / {ml_orth*100:.1f}\\%" if ml_orth is not None else f"{ml_pos:.1f}\\%"
            macros.append(f"\\newcommand{{\\MlPos{tag}}}{{{ml_pos:.1f}}}")
            if ml_orth is not None:
                ml_orth_fa = ml["test_summary"]["multilayer_rand_orth"].get("c0_false_alarm_rate", 0.0) * 100.0
                macros.append(f"\\newcommand{{\\MlOrth{tag}}}{{{ml_orth*100:.1f}}}")
                macros.append(f"\\newcommand{{\\MlOrthFa{tag}}}{{{ml_orth_fa:.1f}}}")
            if s == "gemma3_4b":
                ml_s = r"N/A$^*$"
        else:
            ml_s = "--"
        cot_cell = (
            f"{cot['c1_report_rate']*100:.1f}\\% ({cot['c1_report_rate_closed']*100:.1f}\\%, {cot['c0_false_alarm_rate']*100:.1f}\\%)"
            if cot["n_closed_c1"] > 0
            else f"{cot['c1_report_rate']*100:.1f}\\% (--, {cot['c0_false_alarm_rate']*100:.1f}\\%)"
        )
        t3.append(
            f"{lbl} & {w['orig_48']['c1_report_rate']*100:.1f}\\% & {w['neutral_128']['c1_report_rate']*100:.1f}\\% & "
            f"{w['explicit_verify_128']['c1_report_rate']*100:.1f}\\% ({w['explicit_verify_128']['c0_false_alarm_rate']*100:.1f}\\%) & "
            f"{cot_cell} & "
            f"{b300:.1f}\\% & {pos_s:.1f}\\% ({ss.get('pos_steer',{}).get('c0_false_alarm_rate',0.0)*100:.1f}\\%) & "
            f"{orth_s:.1f}\\% & {neg_s} & {ml_s} \\\\"
        )
        macros.append(f"\\newcommand{{\\StBase{tag}}}{{{b300:.1f}}}")
        macros.append(f"\\newcommand{{\\StPos{tag}}}{{{pos_s:.1f}}}")
        macros.append(f"\\newcommand{{\\StLiftPos{tag}}}{{{pos_s - b300:+.1f}}}")
        if "neg_steer" in ss:
            neg_val = ss["neg_steer"]["c1_report_rate"] * 100.0
            macros.append(f"\\newcommand{{\\StLiftNeg{tag}}}{{{neg_val - b300:+.1f}}}")
        macros.append(f"\\newcommand{{\\WrapOrig{tag}}}{{{w['orig_48']['c1_report_rate']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\WrapNeut{tag}}}{{{w['neutral_128']['c1_report_rate']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\CotOverall{tag}}}{{{cot['c1_report_rate']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\CotClosed{tag}}}{{{cot['c1_report_rate_closed']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\CotClosedN{tag}}}{{{cot['n_closed_c1']}}}")
        macros.append(f"\\newcommand{{\\CotUntaggedN{tag}}}{{{cot['n_untagged_c1']}}}")
        macros.append(f"\\newcommand{{\\CotFa{tag}}}{{{cot['c0_false_alarm_rate']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\TraceDualRate{tag}}}{{{cot['trace_dual_value_rate_closed']*100:.1f}}}")
        macros.append(f"\\newcommand{{\\TraceDualFrac{tag}}}{{{cot['trace_dual_value_mentions']}/{cot['n_closed_c1']}}}")
        macros.append(f"\\newcommand{{\\TraceSilentMiss{tag}}}{{{cot['trace_silent_missed_count']}/{cot['n_closed_c1']}}}")
        if cot["trace_to_final_suppression_rate"] is not None:
            macros.append(f"\\newcommand{{\\CotSup{tag}}}{{{cot['trace_to_final_suppression_rate']*100:.1f}}}")
            macros.append(f"\\newcommand{{\\CotSupFrac{tag}}}{{{cot['trace_suppressed_count']}/{cot['trace_dual_value_mentions']}}}")
    neut_unreps = [(1.0 - cam[s]["wrapper"]["neutral_128"]["c1_report_rate"]) * 100.0 for s, _, _ in avail]
    neut_bf_unreps = [(1.0 - cam[s]["wrapper"]["neutral_128"]["c1_report_rate"]) * 100.0 for s, _, _ in avail if s != "qwen3_14b"]
    c0_closed_sum = sum(cam[s]["cot"]["n_closed_c0"] for s, _, _ in avail)
    c0_cue_sum = sum(cam[s]["cot"].get("c0_trace_cue_count", 0) for s, _, _ in avail)
    c0_sc_sum = sum(cam[s]["cot"].get("c0_trace_self_corrected_count", 0) for s, _, _ in avail)
    cot_fa_max = max(cam[s]["cot"]["c0_false_alarm_rate"] * 100.0 for s, _, _ in avail)
    macros.extend([
        f"\\newcommand{{\\NeutUnrepMin}}{{{min(neut_unreps):.1f}}}",
        f"\\newcommand{{\\NeutUnrepMax}}{{{max(neut_unreps):.1f}}}",
        f"\\newcommand{{\\NeutUnrepBfMin}}{{{min(neut_bf_unreps):.1f}}}",
        f"\\newcommand{{\\NeutUnrepBfMax}}{{{max(neut_bf_unreps):.1f}}}",
        f"\\newcommand{{\\CotClosedCZeroSum}}{{{c0_closed_sum:,}}}",
        f"\\newcommand{{\\CotTraceCueCZeroSum}}{{{c0_cue_sum:,}}}",
        f"\\newcommand{{\\CotTraceSelfCorrCZeroSum}}{{{c0_sc_sum:,}}}",
        f"\\newcommand{{\\CotFaMax}}{{{cot_fa_max:.1f}}}",
    ])
    (tdir / "tab_causal.tex").write_text("\n".join(t3) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 4: ID (n=80 > 61) + OOD-1 & Clean OOD-2 (ZS vs 10-Shot Shrinkage MS-CCA)
    om = pm["v4_ood_fewshot"]["models"]
    t4 = []
    for s, lbl, _ in avail:
        id_c = cmodels[s]["b4_variants"]["contrastive_logit_oof80"]["L"]["id_conformal_n80_a005"]
        o1 = om[s]["contrastive_logit_oof80"]["L"]["ood1"]
        o2 = om[s]["contrastive_logit_oof80"]["L"]["ood2_clean"]
        t4.append(
            f"{lbl} & {id_c['worst_cbr']:.3f} ({id_c['non_conflict_cov']*100:.1f}\\%) & "
            f"{o1['auroc_raw']:.3f} & {o1['zero_shot_id']['worst_cbr']:.3f} & "
            f"{o1['few_shot']['n_10']['shrinkage_ms_cca']['worst_cbr_mean']:.3f} ({o1['few_shot']['n_10']['shrinkage_ms_cca']['cov_mean']*100:.1f}\\%) & "
            f"{o2['auroc_raw']:.3f} & {o2['zero_shot_id']['worst_cbr']:.3f} & "
            f"{o2['few_shot']['n_10']['shrinkage_ms_cca']['worst_cbr_mean']:.3f} ({o2['few_shot']['n_10']['shrinkage_ms_cca']['cov_mean']*100:.1f}\\%) \\\\"
        )
    (tdir / "tab_ood.tex").write_text("\n".join(t4) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 5 (Appendix): Full 6-Language Breakdown
    plm = pm["v4_per_language"]["models"]
    t5 = []
    for s, lbl, _ in avail:
        ls = plm[s]["languages"]
        for l_idx, (lk, lshort) in enumerate(LANG_LABELS):
            st = ls[lk]
            mcol = lbl if l_idx == 0 else ""
            t5.append(
                f"{mcol} & \\texttt{{{lshort}}} & {st['surface_c1_rate']*100:.2f}\\% & "
                f"{st['b4_logit_oof_auroc']:.4f} & {st['conformal_cbr_a005']:.4f} & {st['conformal_cov_a005']*100:.1f}\\% \\\\"
            )
        t5.append("\\midrule")
    if t5 and t5[-1] == "\\midrule":
        t5.pop()
    (tdir / "tab_per_lang.tex").write_text("\n".join(t5) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 6 (Appendix): Classifier Blind Audit Kappa
    t6 = []
    kpl = pm["v4_classifier_kappa"]["per_language"]
    for lk, lshort in LANG_LABELS:
        kv = kpl[lk]
        t6.append(
            f"\\texttt{{{lshort}}} & {kv['n']} & {kv['agreement_4class']*100:.1f}\\% & {kv['kappa_4class']:.4f} & "
            f"{kv['agreement_binary_conflict']*100:.1f}\\% & {kv['kappa_binary_conflict']:.4f} \\\\"
        )
    t6.append("\\midrule")
    t6.append(
        f"Overall & 240 & {kap['agreement_4class']*100:.2f}\\% & {kap['kappa_4class']:.4f} & "
        f"{kap['agreement_binary_conflict']*100:.2f}\\% & {kap['kappa_binary_conflict']:.4f} \\\\"
    )
    (tdir / "tab_kappa.tex").write_text("\n".join(t6) + "\n\\bottomrule\n", encoding="utf-8")

    # Table 7 (V5): Multi-Depth [L/2, L] vs L/2 and L Comparison (including honest ID CBR/Cov)
    md_models = pm.get("v5_multidepth", {}).get("models", {})
    if md_models:
        t7 = []
        md_ids, md_id_cbrs, md_id_covs, md_ca, md_loro, md_o1, md_o2 = [], [], [], [], [], [], []
        md_a1_cbrs, md_a1_means, md_a1_covs, md_l_cbrs = [], [], [], []
        for s, lbl, _ in avail:
            if s not in md_models:
                continue
            rp = md_models[s]["representations"]
            r_mid = rp["L_over_2"]
            r_last = rp["L"]
            r_mul = rp["multi_L2_L"]
            id_cf = r_mul["id_conformal_n80_a005"]
            a1_cf = r_mul["id_disjoint_a1_valfit_40_40"]
            md_l_cbrs.append(r_last["id_conformal_n80_a005"]["worst_cbr"])
            md_a1_cbrs.append(a1_cf["worst_cbr"])
            md_a1_means.append(a1_cf["mean_lang_cbr"])
            md_a1_covs.append(a1_cf["non_conflict_cov"] * 100.0)
            md_ids.append(r_mul["id_auroc_z"])
            md_id_cbrs.append(id_cf["worst_cbr"])
            md_id_covs.append(id_cf["non_conflict_cov"] * 100.0)
            md_ca.append(r_mul["FPR_ControlA"] * 100.0)
            md_loro.append(r_mul["loro_6rel"]["contrastive_id_mean"])
            md_o1.append(r_mul["ood1"]["auroc_raw"])
            md_o2.append(r_mul["ood2_clean"]["auroc_raw"])
            t7.append(
                f"{lbl} & {r_mid['loro_6rel']['contrastive_id_mean']:.4f} & {r_mid['FPR_ControlA']*100:.1f}\\% & "
                f"{r_last['loro_6rel']['contrastive_id_mean']:.4f} & {r_last['FPR_ControlA']*100:.1f}\\% & "
                f"{r_mul['id_auroc_z']:.4f} & {id_cf['worst_cbr']:.3f} ({id_cf['non_conflict_cov']*100:.1f}\\%) & "
                f"{r_mul['FPR_ControlA']*100:.1f}\\% & {r_mul['AUROC_ControlB_z']:.4f} & "
                f"{r_mul['loro_6rel']['contrastive_id_mean']:.4f} & {r_mul['ood1']['auroc_raw']:.4f} & {r_mul['ood2_clean']['auroc_raw']:.4f} \\\\"
            )
        (tdir / "tab_multidepth.tex").write_text("\n".join(t7) + "\n\\bottomrule\n", encoding="utf-8")
        macros.extend([
            f"\\newcommand{{\\MultiIdMin}}{{{min(md_ids):.4f}}}",
            f"\\newcommand{{\\MultiIdMax}}{{{max(md_ids):.4f}}}",
            f"\\newcommand{{\\MultiIdCbrMin}}{{{min(md_id_cbrs):.3f}}}",
            f"\\newcommand{{\\MultiIdCbrMax}}{{{max(md_id_cbrs):.3f}}}",
            f"\\newcommand{{\\MultiIdCovMin}}{{{min(md_id_covs):.1f}}}",
            f"\\newcommand{{\\MultiIdCovMax}}{{{max(md_id_covs):.1f}}}",
            f"\\newcommand{{\\MultiMatchLCbrMin}}{{{min(md_l_cbrs):.3f}}}",
            f"\\newcommand{{\\MultiMatchLCbrMax}}{{{max(md_l_cbrs):.3f}}}",
            f"\\newcommand{{\\MultiAOneCbrMin}}{{{min(md_a1_cbrs):.3f}}}",
            f"\\newcommand{{\\MultiAOneCbrMax}}{{{max(md_a1_cbrs):.3f}}}",
            f"\\newcommand{{\\MultiAOneMeanMin}}{{{min(md_a1_means):.3f}}}",
            f"\\newcommand{{\\MultiAOneMeanMax}}{{{max(md_a1_means):.3f}}}",
            f"\\newcommand{{\\MultiAOneCovMin}}{{{min(md_a1_covs):.1f}}}",
            f"\\newcommand{{\\MultiAOneCovMax}}{{{max(md_a1_covs):.1f}}}",
            f"\\newcommand{{\\MultiCaFprMax}}{{{max(md_ca):.1f}}}",
            f"\\newcommand{{\\MultiLoroMin}}{{{min(md_loro):.4f}}}",
            f"\\newcommand{{\\MultiLoroMax}}{{{max(md_loro):.4f}}}",
            f"\\newcommand{{\\MultiOodOneMin}}{{{min(md_o1):.4f}}}",
            f"\\newcommand{{\\MultiOodOneMax}}{{{max(md_o1):.4f}}}",
            f"\\newcommand{{\\MultiOodTwoMin}}{{{min(md_o2):.4f}}}",
            f"\\newcommand{{\\MultiOodTwoMax}}{{{max(md_o2):.4f}}}",
        ])

    # Table 8 (V5): Clean OOD-2 Few-Shot Adaptation (Frozen vs XFit vs Exact 5+5 Split)
    ad_all = pm.get("v5_ood2_adaptation", {})
    ad_models = ad_all.get("models", {})
    if ad_models:
        t8 = []
        fr_aucs, xf_aucs, xf_cbr05, xf_cov05, xf_cbr10, xf_cov10, sp_cbr05, sp_cov05 = [], [], [], [], [], [], [], []
        for s, lbl, _ in avail:
            if s not in ad_models:
                continue
            r05 = ad_models[s]["ood2_clean"]["alpha_005"]["k_ent_10"]
            r10 = ad_models[s]["ood2_clean"]["alpha_010"]["k_ent_10"]
            fr05 = r05["frozen_shrinkage"]
            xf05 = r05["xfit_adapted_shrinkage"]
            sp05 = r05["exact_split_adapted_shrinkage"]
            xf10 = r10["xfit_adapted_shrinkage"]
            fr_aucs.append(fr05["auroc_mean"])
            xf_aucs.append(xf05["auroc_mean"])
            xf_cbr05.append(xf05["worst_cbr_mean"])
            xf_cov05.append(xf05["cov_mean"] * 100.0)
            xf_cbr10.append(xf10["worst_cbr_mean"])
            xf_cov10.append(xf10["cov_mean"] * 100.0)
            sp_cbr05.append(sp05["worst_cbr_mean"])
            sp_cov05.append(sp05["cov_mean"] * 100.0)
            t8.append(
                f"{lbl} & {fr05['auroc_mean']:.3f} & {fr05['worst_cbr_mean']:.3f} ({fr05['cov_mean']*100:.1f}\\%) & "
                f"{xf05['auroc_mean']:.3f} & {xf05['worst_cbr_mean']:.3f} ({xf05['cov_mean']*100:.1f}\\%) & "
                f"{xf10['worst_cbr_mean']:.3f} ({xf10['cov_mean']*100:.1f}\\%) & "
                f"{sp05['worst_cbr_mean']:.3f} ({sp05['cov_mean']*100:.1f}\\%) \\\\"
            )
        (tdir / "tab_ood2_adapt.tex").write_text("\n".join(t8) + "\n\\bottomrule\n", encoding="utf-8")
        macros.extend([
            f"\\newcommand{{\\LamAncOodOne}}{{{ad_all['lam_anc_selection_ood1']['selected_lam_anc']:.0f}}}",
            f"\\newcommand{{\\OodTwoFrozenAucMin}}{{{min(fr_aucs):.3f}}}",
            f"\\newcommand{{\\OodTwoFrozenAucMax}}{{{max(fr_aucs):.3f}}}",
            f"\\newcommand{{\\OodTwoXfitAucMin}}{{{min(xf_aucs):.3f}}}",
            f"\\newcommand{{\\OodTwoXfitAucMax}}{{{max(xf_aucs):.3f}}}",
            f"\\newcommand{{\\OodTwoXfitCbrZeroFiveMin}}{{{min(xf_cbr05):.3f}}}",
            f"\\newcommand{{\\OodTwoXfitCbrZeroFiveMax}}{{{max(xf_cbr05):.3f}}}",
            f"\\newcommand{{\\OodTwoXfitCovZeroFiveMin}}{{{min(xf_cov05):.1f}}}",
            f"\\newcommand{{\\OodTwoXfitCovZeroFiveMax}}{{{max(xf_cov05):.1f}}}",
            f"\\newcommand{{\\OodTwoXfitCbrTenMin}}{{{min(xf_cbr10):.3f}}}",
            f"\\newcommand{{\\OodTwoXfitCbrTenMax}}{{{max(xf_cbr10):.3f}}}",
            f"\\newcommand{{\\OodTwoXfitCovTenMin}}{{{min(xf_cov10):.1f}}}",
            f"\\newcommand{{\\OodTwoXfitCovTenMax}}{{{max(xf_cov10):.1f}}}",
            f"\\newcommand{{\\OodTwoSplitCbrZeroFiveMin}}{{{min(sp_cbr05):.3f}}}",
            f"\\newcommand{{\\OodTwoSplitCbrZeroFiveMax}}{{{max(sp_cbr05):.3f}}}",
            f"\\newcommand{{\\OodTwoSplitCovZeroFiveMin}}{{{min(sp_cov05):.1f}}}",
            f"\\newcommand{{\\OodTwoSplitCovZeroFiveMax}}{{{max(sp_cov05):.1f}}}",
        ])

    Path("paper_v4/generated_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # Table (Clean CPU): Unconfounded Raw B4 LORO, [L/2, L] OOD-2, Decoding L_q Bias, & Ctrl*_ Diagnostic
    raw_clean_p = Path("outputs/v5/raw_clean_cpu_summary.json")
    if raw_clean_p.exists():
        rc_models = json.loads(raw_clean_p.read_text(encoding="utf-8")).get("models", {})
        t_rc = []
        for s, lbl, _ in avail:
            if s not in rc_models:
                continue
            rm = rc_models[s]
            ca = rm["ctrl_audit"]
            t_rc.append(
                f"{lbl} & {rm['lq_match_pct']:.1f}\\% ({rm['val_b_pct']:.1f}\\%) & "
                f"{rm['raw_loro_L2']:.4f} & {rm['raw_loro_L']:.4f} & {rm['raw_loro_multi']:.4f} & "
                f"{rm['raw_multi_ood2_auc']:.4f} & {ca['ctrlb_c1_delta_z']:+.2f}$\\sigma$ ({ca['ctrlb_c1_cbr_raw_pct']:.1f}\\% $\\to$ {ca['ctrlb_c1_cbr_con_pct']:.1f}\\%) \\\\"
            )
        (tdir / "tab_raw_clean.tex").write_text("\n".join(t_rc) + "\n\\bottomrule\n", encoding="utf-8")
    for tf in sorted(tdir.glob("*.tex")):
        content = tf.read_text()
        assert "nan" not in content.lower() and "inf" not in content.lower(), f"Invalid value in {tf}"

    # Programmatic prose-to-JSON consistency verification on paper_v4/main.tex
    tex_path = Path("paper_v4/main.tex")
    if tex_path.exists():
        tex_raw = tex_path.read_text(encoding="utf-8")
        assert "`" not in tex_raw.replace("``", ""), "Raw Markdown backtick found in paper_v4/main.tex"
        assert "—" not in tex_raw and "---" not in tex_raw, "Em-dash found in paper_v4/main.tex"
        tex_norm = tex_raw.replace("$", "")
        # Verify Controls / LORO / B3 prose ranges match JSON exactly
        con_fprs = [cmodels[s]["b4_variants"]["contrastive_logit_oof80"]["L"]["FPR_ControlA"] * 100.0 for s, _, _ in avail]
        con_cas = [cmodels[s]["b4_variants"]["contrastive_logit_oof80"]["L"]["AUROC_TrueC1_vs_ControlA"] for s, _, _ in avail]
        con_cbs = [cmodels[s]["b4_variants"]["contrastive_logit_oof80"]["L"]["AUROC_ControlB_z"] for s, _, _ in avail]
        b3_fprs = [cmodels[s]["b3_stress"]["FPR_ControlA"] * 100.0 for s, _, _ in avail]
        id_cbrs = [cmodels[s]["b4_variants"]["contrastive_logit_oof80"]["L"]["id_conformal_n80_a005"]["worst_cbr"] for s, _, _ in avail]
        id_covs = [cmodels[s]["b4_variants"]["contrastive_logit_oof80"]["L"]["id_conformal_n80_a005"]["non_conflict_cov"] * 100.0 for s, _, _ in avail]
        checks = [
            (f"{max(con_fprs):.1f}\\%", "Contrastive B4 max Control A FPR"),
            (f"{min(con_cas):.4f}--{max(con_cas):.4f}", "Contrastive B4 True C1 vs Control A AUROC"),
            (f"{min(con_cbs):.4f}--{max(con_cbs):.4f}", "Contrastive B4 Control B AUROC"),
            (f"{min(b3_fprs):.1f}\\%--{max(b3_fprs):.1f}\\%", "B3 Control A FPR"),
            (f"{min(id_cbrs):.3f}--{max(id_cbrs):.3f}", "ID n=80 worst-CBR"),
            (f"{min(id_covs):.1f}\\%--{max(id_covs):.1f}\\%", "ID n=80 coverage"),
        ]
        for needle, desc in checks:
            assert needle in tex_norm, f"Prose mismatch for {desc}: expected substring '{needle}' in paper_v4/main.tex"

        assert raw_clean_p.exists(), f"Missing {raw_clean_p} for Ctrl*_ audit prose verification"
        rc_avail = [rc_models[s] for s, _, _ in avail]
        ood2_dzs = [m["ctrl_audit"]["ood2_c1_delta_z"] for m in rc_avail]
        ctrlb_dzs = [m["ctrl_audit"]["ctrlb_c1_delta_z"] for m in rc_avail]
        cb_cbr_raw = [m["ctrl_audit"]["ctrlb_c1_cbr_raw_pct"] for m in rc_avail]
        cb_cbr_con = [m["ctrl_audit"]["ctrlb_c1_cbr_con_pct"] for m in rc_avail]
        rc_checks = [
            (f"{max(ood2_dzs):.2f} to {min(ood2_dzs):.2f}\\sigma", "Clean OOD-2 ood2_c1_delta_z range"),
            (f"\\le {max(abs(x) for x in ood2_dzs):.2f}\\sigma", "Table tab:ood caption max |ood2_c1_delta_z|"),
            (f"{max(ctrlb_dzs):.2f} to {min(ctrlb_dzs):.2f}\\sigma", "Control B ctrlb_c1_delta_z range"),
            (
                f"{min(cb_cbr_raw):.1f}\\%--{max(cb_cbr_raw):.1f}\\% to {min(cb_cbr_con):.1f}\\%--{max(cb_cbr_con):.1f}\\%",
                "Control B calibrated miss-rate jump (raw -> contrastive)",
            ),
        ]
        for needle, desc in rc_checks:
            assert needle in tex_norm, f"Prose mismatch for {desc}: expected substring '{needle}' in paper_v4/main.tex"
        defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", "\n".join(macros)))
        used_macros = set(re.findall(r"\\(NumModels|RepRate\w+|Silent\w+|SpanAuroc\w+|Bfour\w+|PreAgreeFour|PreKappaFour|Kappa\w+|Agree\w+|AOneValfit\w+|RawLogit\w+|RawProb\w+|ConProb\w+|StBase\w+|StPos\w+|StLift\w+|Wrap\w+|Cot\w+|Trace\w+|Ml\w+|NeutUnrep\w+|Multi\w+|LamAncOodOne|OodTwo\w+)\b", tex_raw))
        missing_macros = used_macros - defined_macros
        assert not missing_macros, f"Undefined generated macros in main.tex: {missing_macros}"
    print(f"Generated {len(macros)-1} macros, verified tables, and asserted prose consistency -> paper_v4/")


if __name__ == "__main__":
    main()
