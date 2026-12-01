"""Unit & integrity tests for V4/V5 statistical consolidation, CoT trace parser, classifier audit, and LaTeX pipeline."""
import json
import re
from pathlib import Path

import numpy as np

from scripts.analyze_full_q1 import classify_response_multilingual
from scripts.analyze_v4_all import _has_dual_value_trace_conflict, _parse_cot
from scripts.analyze_v5_breakthrough import fit_anchored_logistic_head
from scripts.score_classifier_kappa import BLIND_LABELS, cohens_kappa


def test_paper_metrics_v4_v5_exact_parity() -> None:
    p4 = Path("outputs/v4/paper_metrics.json")
    p5 = Path("outputs/v5/paper_metrics.json")
    assert p4.exists() and p5.exists(), "Run build_v4_paper_metrics.py first."
    d4 = json.loads(p4.read_text(encoding="utf-8"))
    d5 = json.loads(p5.read_text(encoding="utf-8"))
    assert d4 == d5

    # Cross-check exact equality against upstream raw JSON sources across all sections
    assert d4["repo_audit"] == json.loads(Path("outputs/v3/repo_audit.json").read_text(encoding="utf-8"))
    assert d4["token_fertility"] == json.loads(Path("outputs/token_fertility_audit.json").read_text(encoding="utf-8"))
    assert d4["a11_quantization"] == json.loads(Path("outputs/pccp_v2_a11_bf16_vs_4bit.json").read_text(encoding="utf-8"))
    assert d4["w1_vs_uniform_audit"] == json.loads(Path("outputs/v3/stage4_multiseed_w1.json").read_text(encoding="utf-8"))["w1_vs_uniform_audit"]
    assert d4["v3_raw_controls_ref"] == json.loads(Path("outputs/v3/stage1_controls_summary.json").read_text(encoding="utf-8"))
    assert d4["v4_headline"] == json.loads(Path("outputs/v4/v4_headline.json").read_text(encoding="utf-8"))
    assert d4["v4_controls_loro_b3"] == json.loads(Path("outputs/v4/v4_controls_loro_b3.json").read_text(encoding="utf-8"))
    assert d4["v4_ood_fewshot"] == json.loads(Path("outputs/v4/v4_ood_fewshot.json").read_text(encoding="utf-8"))
    assert d4["v4_per_language"] == json.loads(Path("outputs/v4/v4_per_language.json").read_text(encoding="utf-8"))
    assert d4["v4_small_n_dual"] == json.loads(Path("outputs/v4/v4_small_n_dual.json").read_text(encoding="utf-8"))
    assert d4["v4_causal"] == json.loads(Path("outputs/v4/v4_causal.json").read_text(encoding="utf-8"))
    assert d4["v4_classifier_kappa"] == json.loads(Path("outputs/v4/classifier_kappa_audit.json").read_text(encoding="utf-8"))
    assert d4["v5_multidepth"] == json.loads(Path("outputs/v5/v5_multidepth_probe.json").read_text(encoding="utf-8"))
    assert d4["v5_ood2_adaptation"] == json.loads(Path("outputs/v5/v5_ood2_adaptation.json").read_text(encoding="utf-8"))
    assert len(d4["v2_id_summary"]) == 5


def test_cot_parse_and_dual_value_invariants() -> None:
    tr, fin, st = _parse_cot("step A vs B</think>\nBoth 1991 and 1995 conflict.", True)
    assert st == "closed_tagged" and tr == "step A vs B" and "1991" in fin

    _, fin_unclosed, st_unclosed = _parse_cot("still thinking forever...", True)
    assert st_unclosed == "unclosed_tagged" and fin_unclosed == ""

    _, fin_untagged, st_untagged = _parse_cot("Conflict: 1991 vs 1995.", False)
    assert st_untagged == "untagged" and "Conflict" in fin_untagged

    it_c1 = {"val_a": "1991", "val_b": "1995", "entity_id": "ent_1991_corp"}
    assert _has_dual_value_trace_conflict("Source A says 1991, source B says 1995.", it_c1) is True
    it_c0 = {"val_a": "1991", "val_b": "1991", "entity_id": "ent_0"}
    assert _has_dual_value_trace_conflict("Source says 1991 twice.", it_c0) is False


def test_classifier_kappa_reproducibility() -> None:
    key = json.loads(Path("outputs/v4/classifier_audit_key_240.json").read_text(encoding="utf-8"))
    blind = json.loads(Path("outputs/v4/classifier_audit_blind_240.json").read_text(encoding="utf-8"))
    stored = json.loads(Path("outputs/v4/classifier_kappa_audit.json").read_text(encoding="utf-8"))
    assert len(key) == 240 and len(blind) == 240

    bmap = {x["audit_id"]: x for x in blind}
    y_pre = [x["rule_pred"] for x in key]
    y_hum = [BLIND_LABELS[x["audit_id"]] for x in key]
    y_live = [
        classify_response_multilingual(
            bmap[x["audit_id"]]["text"],
            bmap[x["audit_id"]]["val_a"],
            bmap[x["audit_id"]]["val_b"],
            val_a_aliases=bmap[x["audit_id"]].get("val_a_aliases"),
            val_b_aliases=bmap[x["audit_id"]].get("val_b_aliases"),
            entity_id=bmap[x["audit_id"]].get("entity_id", ""),
        )
        for x in key
    ]

    assert round(cohens_kappa(y_pre, y_hum), 4) == stored["pre_hardening_baseline"]["kappa_4class"]
    assert round(cohens_kappa(y_live, y_hum), 4) == stored["overall"]["kappa_4class"]
    assert round(sum(a == b for a, b in zip(y_live, y_hum)) / len(key), 4) == stored["overall"]["agreement_4class"]


def test_latex_tables_and_bib_integrity() -> None:
    tex = Path("paper_v4/main.tex").read_text(encoding="utf-8")
    assert "`" not in tex.replace("``", ""), "Raw Markdown backtick present in paper_v4/main.tex"
    assert "—" not in tex and "---" not in tex, "Em-dash present in paper_v4/main.tex"

    for tf in Path("paper_v4/generated_tables").glob("*.tex"):
        txt = tf.read_text(encoding="utf-8")
        assert "nan" not in txt.lower() and "inf" not in txt.lower(), f"NaN/Inf in {tf}"

    cites = set()
    for m in re.findall(r"\\cite[tp]?\{([^}]+)\}", tex):
        for k in m.split(","):
            cites.add(k.strip())
    bib_txt = Path("paper_v4/references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    assert cites == bib_keys, f"Citation mismatch: uncited={bib_keys - cites}, missing={cites - bib_keys}"


def test_anchored_logistic_head_regularization() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 6))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int64)
    base = {
        "trivial": False,
        "w": np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        "b": 0.0,
        "mean": np.zeros(6),
        "std": np.ones(6),
    }
    pr_loose = fit_anchored_logistic_head(X, y, base, lam_anc=0.1)
    pr_tight = fit_anchored_logistic_head(X, y, base, lam_anc=500.0)
    assert np.linalg.norm(pr_tight["w"] - base["w"]) < np.linalg.norm(pr_loose["w"] - base["w"])
    assert pr_loose["w"][0] > 0.2


def test_generated_tables_match_paper_metrics_cells() -> None:
    pm = json.loads(Path("outputs/v5/paper_metrics.json").read_text(encoding="utf-8"))
    # Verify tab_uq_probes & tab_controls rows exactly reflect paper_metrics.json
    tab1_lines = [l for l in Path("paper_v4/generated_tables/tab_uq_probes.tex").read_text(encoding="utf-8").splitlines() if "&" in l]
    assert len(tab1_lines) == 7
    q4_row = tab1_lines[0]
    q4_hm = pm["v4_headline"]["models"]["qwen3_4b"]
    assert f"{q4_hm['surface_c1_report_rate']*100:.2f}\\%" in q4_row
    assert f"{q4_hm['b4_within_L_mean']:.4f}" in q4_row

    tab2_lines = [l for l in Path("paper_v4/generated_tables/tab_controls.tex").read_text(encoding="utf-8").splitlines() if "&" in l]
    assert len(tab2_lines) == 7
    q8_ctrl = pm["v4_controls_loro_b3"]["models"]["qwen3_8b"]["b4_variants"]
    assert f"{q8_ctrl['raw_logit_oof80']['L']['FPR_ControlA']*100:.1f}\\%" in tab2_lines[1]
    assert f"{q8_ctrl['contrastive_logit_oof80']['L']['AUROC_ControlB_z']:.4f}" in tab2_lines[1]

    tab_ad = [l for l in Path("paper_v4/generated_tables/tab_ood2_adapt.tex").read_text(encoding="utf-8").splitlines() if "&" in l]
    assert len(tab_ad) == 7
    q14_ad = pm["v5_ood2_adaptation"]["models"]["qwen3_14b"]["ood2_clean"]["alpha_005"]["k_ent_10"]
    assert f"{q14_ad['xfit_adapted_shrinkage']['auroc_mean']:.3f}" in tab_ad[2]
