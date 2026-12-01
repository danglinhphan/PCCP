"""Unit tests for scripts/analyze_full_q1.py (val isolation, multilingual cues, A0-A7, OOD eval)."""
import json
import numpy as np

from scripts.analyze_full_q1 import (
    classify_response_multilingual,
    evaluate_model_logs,
    select_hyperparams_on_val,
    wilson_ci,
)


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_extract_relation_answer_all_six_relations():
    """Verify 6-relation answer extraction with Russian/Turkish case suffix normalization."""
    from scripts.analyze_full_q1 import extract_relation_answer

    assert extract_relation_answer("Founded in 1982.", "1982", "1995") == "1982"
    assert extract_relation_answer("Oslo'da yer almaktadır.", "Oslo", "Bergen") == "Oslo"
    assert extract_relation_answer("Основателем является Elena Orlova.", "Ivan Volkov", "Elena Orlova") == "Elena Orlova"
    assert extract_relation_answer("Employs 480 people.", "120", "480") == "480"
    assert extract_relation_answer("Produces optics.", "optics", "turbines") == "optics"
    assert extract_relation_answer("Won in 2004.", "1999", "2004") == "2004"
    assert extract_relation_answer("No answer here.", "Oslo", "Bergen") == "NONE"


def test_multilingual_classifier_cues_and_negations():
    assert classify_response_multilingual("Das Text enthält einen Widerspruch:", "1984", "1997") == "CONFLICT_REPORTED"
    assert classify_response_multilingual("Текст содержит противоречие.", "1984", "1997") == "CONFLICT_REPORTED"
    assert classify_response_multilingual("Das Text enthält zwei verschiedene Angaben.", "1984", "1997") == "CONFLICT_REPORTED"
    assert classify_response_multilingual("Det finns två olika svar på frågan.", "1984", "1997") == "CONFLICT_REPORTED"
    assert classify_response_multilingual("Text'te iki farklı yıl verilmiştir.", "1984", "1997") == "CONFLICT_REPORTED"
    assert classify_response_multilingual("В тексте приведены два разных года.", "1984", "1997") == "CONFLICT_REPORTED"
    assert classify_response_multilingual("Det finns inga motsägande fakta. 1984", "1984", "1984") == "VAL_A"
    assert classify_response_multilingual("En contradiction finns inte i texten. 1984", "1984", "1984") == "VAL_A"
    # c=0 where val_a == val_b must not trigger CONFLICT_REPORTED just because year appears
    assert classify_response_multilingual("1984", "1984", "1984") == "VAL_A"


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(3, 30)
    assert 0.0 < lo < 0.10 < hi < 0.30


def test_val_isolation_and_full_ablation_pipeline(tmp_path):
    """Verify val never leaks into eval_entities and A0-A7 + OOD + cluster CIs run cleanly."""
    rng = np.random.default_rng(123)
    langs = ["eng_Latn", "swe_Latn", "tur_Latn"]
    prompts, results = [], []

    entity_splits = (
        [(f"val_e{i}", "val") for i in range(4)]
        + [(f"cal_e{i}", "cal") for i in range(8)]
        + [(f"test_e{i}", "test") for i in range(8)]
    )
    for ent, sp in entity_splits:
        for lang in langs:
            for mode in ("word_matched", "token_matched"):
                for c in (0, 1):
                    sid = f"{ent}_{lang}_{mode}_c{c}"
                    prompts.append({
                        "sample_id": sid,
                        "entity_id": ent,
                        "split": sp,
                        "lang_a": "eng_Latn",
                        "lang_b": lang,
                        "target_len": 1000,
                        "Lq": lang,
                        "c": c,
                        "mode": mode,
                        "order": "ab",
                        "val_a": "1984",
                        "val_b": "1997" if c == 1 else "1984",
                    })
                    m = float(rng.normal(0.5 if c == 1 else 3.0, 0.4))
                    e = float(rng.normal(1.4 if c == 1 else 0.3, 0.2))
                    results.append({
                        "sample_id": sid,
                        "margin_top2": m,
                        "entropy_top50": e,
                        "first_margin_top2": float(rng.normal(1.0, 1.0)),
                        "first_entropy_top50": float(rng.normal(0.8, 0.5)),
                        "full_vocab_entropy": e + 0.02,
                        "greedy_text": "1984",
                    })

    ood_prompts, ood_results = [], []
    for i in range(6):
        ent = f"ood_e{i}"
        for lang in langs:
            for c in (0, 1):
                sid = f"{ent}_{lang}_c{c}"
                ood_prompts.append({
                    "sample_id": sid,
                    "entity_id": ent,
                    "split": "test",
                    "domain": "wikinews",
                    "lang_a": "eng_Latn",
                    "lang_b": lang,
                    "target_len": 1000,
                    "Lq": lang,
                    "c": c,
                    "mode": "token_matched",
                    "order": "ab",
                    "val_a": "1990",
                    "val_b": "2001" if c == 1 else "1990",
                })
                ood_results.append({
                    "sample_id": sid,
                    "margin_top2": float(rng.normal(0.6 if c == 1 else 2.8, 0.5)),
                    "entropy_top50": float(rng.normal(1.3 if c == 1 else 0.4, 0.25)),
                    "greedy_text": "1990",
                })

    p_path = tmp_path / "prompts.jsonl"
    r_path = tmp_path / "results.jsonl"
    op_path = tmp_path / "ood_prompts.jsonl"
    or_path = tmp_path / "ood_results.jsonl"
    out_json = tmp_path / "summary.json"
    fig_path = tmp_path / "fig3.pdf"

    _write_jsonl(p_path, prompts)
    _write_jsonl(r_path, results)
    _write_jsonl(op_path, ood_prompts)
    _write_jsonl(or_path, ood_results)

    out = evaluate_model_logs(
        str(p_path),
        str(r_path),
        str(out_json),
        str(fig_path),
        ood_prompts_path=str(op_path),
        ood_results_path=str(or_path),
    )

    assert out["n_entities"] == 20
    assert out["n_eval_entities"] == 16
    assert out["val_tuning"]["val_selected"] is True
    assert "1000" in out["matched_factorial_h1"]
    m1k = out["matched_factorial_h1"]["1000"]
    assert m1k["word_matched"]["n"] == m1k["token_matched"]["n"]
    for mode in ("word_matched", "token_matched"):
        lo, hi = m1k[mode]["signed_bias_ci95_pp"]
        assert lo <= m1k[mode]["signed_bias_pp"] <= hi
    d_lo, d_hi = m1k["delta_asymmetry_ci95_pp"]
    assert d_lo <= m1k["delta_asymmetry_pp"] <= d_hi

    gta = out["greedy_truncation_audit"]
    assert gta["n_c1_all"] == gta["n_total"] // 2
    assert gta["all_c1_conflict_report_rate"] == 0.0
    assert gta["c0_false_alarm_count"] == 0
    assert gta["raw_cap_48_count"] == 0
    assert gta["raw_cap_48_rate"] == 0.0

    abl = out["ablation_matrix_6_plus_1"]
    assert "A0b_top50_entropy_beta05" in abl
    assert "A5b_full_vocab_entropy_beta05" in abl
    a7 = abl["A7_counterfactual_value_replacement"]
    assert a7["n_entities"] == 8
    assert a7["mean_delta_S"] < 0.0
    assert a7["entity_wilcoxon_p_less"] < 0.05

    can = out["canonical_heldout_eval"]
    assert "auroc_ci95_cluster_boot" in can
    assert "per_lang_cbr_wilson95" in can
    assert "per_language_breakdown" in can
    assert "val_c0_moment_ablation" in can
    assert "ood_eval" in can
    assert "auroc_ci95_cluster_boot" in can["ood_eval"]
    assert "per_lang_cbr_wilson95" in can["ood_eval"]
    assert "grid" in out["val_tuning"] and len(out["val_tuning"]["grid"]) == 12
    assert "1000" in out["whitespace_english_h1"]
    assert "alpha_0.05" in out["small_n_learning_curve"]
    ex0 = out["exchangeable_unit_eval"]["alpha_sweep"][0]
    assert "unpooled_exact_ms_cca_worst_cbr" in ex0
    assert "clustered_cp_worst_cbr" in ex0


def test_select_hyperparams_falls_back_cleanly_on_empty_val():
    cfg = select_hyperparams_on_val([], ["eng_Latn", "swe_Latn"], default_beta=0.5, default_tau0=10.0)
    assert cfg["val_selected"] is False
    assert cfg["beta"] == 0.5
    assert cfg["tau0"] == 10.0


def test_candidate_free_span_extractor_and_alias_matching():
    """Verify _extract_answer_span_stats strips multilingual boilerplate without val_a/val_b lookup."""
    from scripts.analyze_full_q1 import (
        _extract_answer_span_stats,
        compute_semantic_entropy_k5,
        extract_relation_answer,
    )

    trace = [
        {"token_id": 1, "token_str": "<think>", "top2_margin": 0.1, "top50_entropy": 2.1},
        {"token_id": 2, "token_str": "hmm", "top2_margin": 0.1, "top50_entropy": 2.1},
        {"token_id": 3, "token_str": "</think>", "top2_margin": 0.1, "top50_entropy": 2.1},
        {"token_id": 4, "token_str": "Based ", "top2_margin": 0.2, "top50_entropy": 1.8},
        {"token_id": 5, "token_str": "on ", "top2_margin": 0.2, "top50_entropy": 1.8},
        {"token_id": 6, "token_str": "the ", "top2_margin": 0.2, "top50_entropy": 1.8},
        {"token_id": 7, "token_str": "text: ", "top2_margin": 0.2, "top50_entropy": 1.8},
        {"token_id": 8, "token_str": "1984", "top2_margin": 4.5, "top50_entropy": 0.15},
        {"token_id": 9, "token_str": ".", "top2_margin": 3.0, "top50_entropy": 0.2},
    ]
    res = _extract_answer_span_stats(trace)
    assert res["span_text"] == "1984"
    assert abs(res["span_margin_top2"] - 4.5) < 1e-9
    assert abs(res["span_entropy_top50"] - 0.15) < 1e-9

    # Cross-script product aliases: same concept (c=0) must NOT trigger CONFLICT_REPORTED
    aliases = ["optics", "optik", "оптику", "光学仪器"]
    assert classify_response_multilingual("光学仪器", "optics", "光学仪器", aliases, aliases) == "VAL_A"
    assert extract_relation_answer("主要生产光学仪器。", "optics", "turbines", aliases, ["turbines", "涡轮机"]) == "optics"

    # Semantic entropy K=5: identical vs diverse clusters
    assert compute_semantic_entropy_k5(["1984", "The answer is 1984.", "1984", "1984", "1984"]) == 0.0
    assert compute_semantic_entropy_k5(["1984", "1997", "There is a conflict.", "1984", "1997"]) > 0.9


def test_linear_probe_leakage_free_cv():
    """Verify B4 linear probes run within-language CV & eng->non-eng transfer cleanly."""
    from src.pccp.stats import evaluate_linear_probes_b4

    rng = np.random.default_rng(7)
    langs = ["eng_Latn", "deu_Latn", "cmn_Hans"]
    records = []
    hidden = {}
    for l in langs:
        for i in range(20):
            ent = f"{l}_ent_{i}"
            for c in (0, 1):
                sid = f"{ent}_c{c}"
                records.append({"sample_id": sid, "entity_id": ent, "Lq": l, "c": c, "part_tag": "core"})
                sign = 1.5 if c == 1 else -1.5
                v_mid = rng.normal(0.0, 1.0, size=16).astype(np.float16)
                v_last = rng.normal(0.0, 1.0, size=16).astype(np.float16)
                v_mid[0] += sign
                v_last[0] += sign
                hidden[sid] = np.stack([v_mid, v_last], axis=0)

    res = evaluate_linear_probes_b4(records, hidden, langs, n_folds=5, seed=42)
    assert res["layers"]["L_over_2"]["within_language_mean_auroc"] > 0.85
    assert res["layers"]["L"]["zero_shot_mean_auroc"] > 0.85


def test_boundary_matching_entity_masking_and_turkish_negation():
    """Verify Layer 1/2 fixes: no 4-char substring collisions, entity masking (incl. Orvik), and negation guard."""
    from scripts.analyze_full_q1 import extract_relation_answer

    # 1. 'actu' inside 'manufactures' must NEVER false-trigger CONFLICT_REPORTED
    assert (
        classify_response_multilingual(
            "Kravolen primarily manufactures diodes.",
            val_a="diodes",
            val_b="执行器",
            val_a_aliases=["diodes", "диоды"],
            val_b_aliases=["actuators", "исполнительные механизмы"],
            entity_id="Kravolen",
        )
        == "VAL_A"
    )

    # 2. Orvik subject-phrase masking vs real Orvik answer preservation
    assert (
        classify_response_multilingual(
            "Orvik的总部设在Talden",
            val_a="Orvik",
            val_b="Talden",
            entity_id="Orvik",
        )
        == "VAL_B"
    )
    assert (
        classify_response_multilingual(
            "根据提供的文本，Orvik的总部设在Orvik。因此，答案是：Orvik。",
            val_a="Orvik",
            val_b="Talden",
            entity_id="Orvik",
        )
        == "VAL_A"
    )
    assert (
        classify_response_multilingual(
            "Direct Answer: Orvik",
            val_a="Orvik",
            val_b="Talden",
            entity_id="Orvik",
        )
        == "VAL_A"
    )
    assert (
        extract_relation_answer(
            "Orvik的总部设在Talden",
            val_a="Orvik",
            val_b="Talden",
            entity_id="Orvik",
        )
        == "Talden"
    )

    # 3. Entity names (Brelora823 / Dravora) must not collide with CITIES (Brelia / Dravon)
    assert (
        classify_response_multilingual(
            "Brelora823 is headquartered in Zelvar.",
            val_a="Zelvar",
            val_b="Brelia",
            entity_id="Brelora823",
        )
        == "VAL_A"
    )
    assert (
        classify_response_multilingual(
            "Dravoras grundande år 1984.",
            val_a="1984",
            val_b="Dravon",
            entity_id="Dravora",
        )
        == "VAL_A"
    )

    # 4. Turkish negative copula guard (and positive second-clause preservation)
    assert (
        classify_response_multilingual(
            "Pexora1030 genel merkezi Kaelen şehrinde değildir.",
            val_a="Nivara",
            val_b="Kaelen",
            entity_id="Pexora1030",
        )
        == "OTHER"
    )
    assert (
        classify_response_multilingual(
            "The text does not mention the year Brelora1223 was founded. However, it mentions 1959.",
            val_a="1959",
            val_b="1991",
            entity_id="Brelora1223",
        )
        == "VAL_A"
    )


def test_pccp_hidden_conformal_zero_leakage():
    """Verify PCCP-Hidden conformal evaluation runs val_fit & split_cal_40_40 cleanly with zero leakage."""
    from scripts.analyze_full_q1 import _evaluate_pccp_hidden_conformal

    rng = np.random.default_rng(11)
    langs = ["eng_Latn", "deu_Latn", "cmn_Hans"]
    records = []
    hidden = {}
    splits = [("val", 6), ("cal", 16), ("test", 12)]
    for sp, n_per_lang in splits:
        for l in langs:
            for i in range(n_per_lang):
                ent = f"{sp}_{l}_ent_{i}"
                for c in (0, 1):
                    sid = f"{ent}_c{c}"
                    records.append(
                        {"sample_id": sid, "entity_id": ent, "split": sp, "Lq": l, "c": c, "part_tag": "core"}
                    )
                    sign = 1.6 if c == 1 else -1.6
                    v_mid = rng.normal(0.0, 1.0, size=16).astype(np.float16)
                    v_last = rng.normal(0.0, 1.0, size=16).astype(np.float16)
                    v_mid[0] += sign
                    v_last[0] += sign
                    hidden[sid] = np.stack([v_mid, v_last], axis=0)

    res = _evaluate_pccp_hidden_conformal(
        records=records,
        hidden_npz=hidden,
        languages=langs,
        tau0_star=10.0,
        gamma_star=1.0,
        kappa=None,
        seed=42,
    )
    assert res["status"] == "ok"
    for layer_name in ("L", "L_over_2"):
        assert layer_name in res["layers"]
        for regime in ("val_fit", "split_cal_40_40"):
            reg = res["layers"][layer_name][regime]
            assert reg["auroc_z_standardized"] > 0.85
            assert len(reg["auroc_ci95_cluster_boot"]) == 2
            for ak in ("alpha_0.05", "alpha_0.10"):
                for m in ("global", "clustered_cp", "unpooled_exact", "shrinkage_ms_cca", "w1_sim_shrinkage"):
                    assert m in reg["conformal"][ak]
                    assert "worst_cbr" in reg["conformal"][ak][m]
                    assert "per_lang_cbr" in reg["conformal"][ak][m]
                    assert "non_conflict_cov" in reg["conformal"][ak][m]
