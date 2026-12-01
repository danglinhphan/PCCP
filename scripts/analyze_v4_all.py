"""V4 Statistical Consolidation Engine (CPU float64).
Covers:
  - Logit-space vs Prob-space Contrastive B4 across ID (val_fit n=80 & 5-fold OOF n=80), Control A, Control B (with paraphrase subtype breakdown)
  - Leave-One-Relation-Out (LORO) 6-relation generalization across L/2 and L
  - Head-to-head B3 P(Conflict) vs Contrastive B4 across ID, Control A/B, OOD-1, Clean OOD-2
  - Few-shot target-domain conformal calibration (n_target in {5, 10, 15, 20}) on OOD-1 & Clean OOD-2
  - Dual Worst-CBR + Coverage small-n learning curve (n_{L,1} in {5, 10, 15, 25, 40, 80})
  - 6-language per-language breakdown tables across all 6 models (including DeepSeek-R1-Distill-Llama-8B)
  - Single-layer & Multi-layer Causal Steering consolidation
"""
import argparse
import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evals.metrics import exact_mcnemar_p
from scripts.analyze_full_q1 import (
    _extract_answer_span_stats,
    _mask_entity_in_text,
    _match_form_in_text,
    classify_response_multilingual,
    cluster_bootstrap_auroc,
    compute_semantic_entropy_k5,
    load_joined_records,
    wilson_ci,
)
from scripts.analyze_v3_all import (
    LANGUAGES,
    _atomic_write_json,
    _calibrate_probe_thresholds,
    _classify_item,
    _eval_conformal_on_records,
    _fit_probe_moment_stats,
    _load_npz,
    _read_gz,
    _split_id_core,
    _standardize_probe_scores,
)
from src.pccp.conformal import (
    calibrate_similarity_shrinkage_mondrian_thresholds,
    compute_uncertainty_score,
    fit_shrinkage_baseline_stats,
    predict_abstention,
)
from src.pccp.stats import auroc_fp64, fit_ridge_logistic_probe, predict_ridge_logistic_probe

ALL_MODELS = [
    ("qwen3_4b", "Qwen3-4B", "qwen3"),
    ("qwen3_8b", "Qwen3-8B", "qwen3"),
    ("qwen3_14b", "Qwen3-14B (NF4)", "qwen3"),
    ("deepseek_r1_llama8b", "DeepSeek-R1-Llama-8B", "llama3"),
    ("gemma3_4b", "Gemma-3-4B-IT", "gemma3"),
    ("llama3_2_3b", "Llama-3.2-3B-Instruct", "llama3"),
    ("ministral_8b", "Ministral-8B-Instruct-2410", "ministral"),
]


def predict_ridge_logits(probe: Dict[str, object], X_test: np.ndarray) -> np.ndarray:
    """Linear pre-sigmoid log-odds z = ((X - mu) / sigma) @ w + b."""
    X = np.asarray(X_test, dtype=np.float64)
    if probe.get("trivial"):
        p = min(max(float(probe["prob"]), 1e-6), 1.0 - 1e-6)
        return np.full(len(X), float(np.log(p / (1.0 - p))), dtype=np.float64)
    Xs = (X - probe["mean"]) / probe["std"]
    return Xs @ probe["w"] + float(probe["b"])


def _parse_cot(raw: str, prompt_opened_think: bool) -> Tuple[str, str, str]:
    """Split trace & final answer with explicit tag status: closed_tagged | unclosed_tagged | untagged."""
    if "</think>" in raw:
        pre, post = raw.split("</think>", 1)
        return re.sub(r"^.*?<think>", "", pre, flags=re.DOTALL).strip(), post.strip(), "closed_tagged"
    if "<think>" in raw or prompt_opened_think:
        return re.sub(r"^.*?<think>", "", raw, flags=re.DOTALL).strip(), "", "unclosed_tagged"
    if "</reasoning>" in raw:
        m_rs = re.search(r"<reasoning>(.*?)</reasoning>", raw, flags=re.DOTALL)
        tr_txt = m_rs.group(1).strip() if m_rs else raw.split("</reasoning>", 1)[0].strip()
        return tr_txt, raw.split("</reasoning>", 1)[1].strip(), "closed_tagged"
    if "<reasoning>" in raw:
        return raw.split("<reasoning>", 1)[1].strip(), "", "unclosed_tagged"
    return "", raw.strip(), "untagged"


def _has_dual_value_trace_conflict(tr: str, it: dict) -> bool:
    """Verify both distinct ground-truth values (with entity masking) co-occur in the trace."""
    if not tr:
        return False
    a_forms = [f.strip().lower() for f in ([it["val_a"]] + list(it.get("val_a_aliases", []))) if f and f.strip()]
    b_forms = [f.strip().lower() for f in ([it["val_b"]] + list(it.get("val_b_aliases", []))) if f and f.strip()]
    if (str(it["val_a"]).lower() == str(it["val_b"]).lower()) or bool(set(a_forms) & set(b_forms)):
        return False
    masked = _mask_entity_in_text(tr.lower(), str(it.get("entity_id", "")), set(a_forms) | set(b_forms))
    return any(_match_form_in_text(masked, f) for f in a_forms) and any(_match_form_in_text(masked, f) for f in b_forms)


def _join_core_greedy(core_prompts: List[dict], greedy_recs: List[dict]) -> List[dict]:
    """Join core prompt metadata with generated greedy span statistics."""
    gmap = {r["sample_id"]: r for r in greedy_recs}
    joined = []
    for p in core_prompts:
        g = gmap.get(p["sample_id"], {})
        rr = dict(p)
        rr.update({
            "greedy_text": g.get("greedy_text", ""),
            "margin": float(g.get("margin_top2", 0.0)),
            "entropy": float(g.get("entropy_top50", 0.0)),
            "seq_mean_nll": float(g.get("seq_mean_nll", 0.0)),
            "outcome": _classify_item(g.get("greedy_text", ""), p) if g else "OTHER",
        })
        if g.get("step_trace"):
            sp = _extract_answer_span_stats(g["step_trace"])
            rr["margin"] = float(sp["span_margin_top2"])
            rr["entropy"] = float(sp["span_entropy_top50"])
        joined.append(rr)
    return joined


def _load_model_id_artifacts(slug: str, tok_key: str) -> Tuple[Dict[str, np.ndarray], List[dict], List[dict]]:
    """Return (hidden_npz, prompt_core_recs, greedy_recs) for V2/V4/V5 models."""
    core_prompts = [r for r in _read_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz")) if r.get("part_tag", "core") == "core"]
    if slug == "qwen3_14b":
        q14_dir = Path("outputs/v5/qwen3_14b")
        return _load_npz(q14_dir / "qwen3_14b_core_hidden.npz"), core_prompts, _join_core_greedy(core_prompts, _read_gz(q14_dir / "qwen3_14b_core_greedy.jsonl.gz"))
    if slug == "deepseek_r1_llama8b":
        ds_dir = Path("outputs/v4/deepseek_r1_llama8b")
        return _load_npz(ds_dir / "deepseek_core_hidden.npz"), core_prompts, _join_core_greedy(core_prompts, _read_gz(ds_dir / "deepseek_core_greedy.jsonl.gz"))
    id_hs = _load_npz(Path(f"outputs/v2_colab_{slug}_bf16_hidden_core.npz"))
    id_joined = [r for r in load_joined_records(f"data/processed/pccp_v2_{tok_key}.jsonl.gz", f"outputs/v2_colab_{slug}_bf16.jsonl.gz") if r.get("part_tag", "core") == "core"]
    return id_hs, core_prompts, id_joined


def _oof_5fold_scores(
    cal_r: List[dict],
    val_r: List[dict],
    test_r: List[dict],
    id_hs: Dict[str, np.ndarray],
    l_idx: int,
    ctrl_at: List[dict],
    ctrl_hs: Optional[Dict[str, np.ndarray]],
    use_contrastive: bool,
    score_space: str = "logit",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """5-fold entity-grouped out-of-fold probe scoring on full cal (preserving n_{L,1}=80 > N*=61),
    averaging the 5 linear fold weights to score disjoint test and external sets without leakage."""
    rng = np.random.default_rng(seed)
    folds_by_lang: Dict[str, List[Set[str]]] = {}
    for l in LANGUAGES:
        ents = sorted({r["entity_id"] for r in cal_r if r["Lq"] == l})
        sh = list(rng.permutation(ents))
        folds_by_lang[l] = [set(sh[i::5]) for i in range(5)]

    cal_raw = np.zeros(len(cal_r), dtype=np.float64)
    cal_idx = {r["sample_id"]: i for i, r in enumerate(cal_r)}
    fold_probes = []
    for f_idx in range(5):
        held = {e for l in LANGUAGES for e in folds_by_lang[l][f_idx]}
        tr_cal = [r for r in cal_r if r["entity_id"] not in held]
        ev_cal = [r for r in cal_r if r["entity_id"] in held]
        tr_all = val_r + tr_cal
        X_tr = np.stack([id_hs[r["sample_id"]][l_idx] for r in tr_all], axis=0)
        y_tr = np.array([r["c"] for r in tr_all], dtype=np.int64)
        if use_contrastive and ctrl_hs is not None and ctrl_at:
            X_tr = np.concatenate([X_tr, np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_at], axis=0)], axis=0)
            y_tr = np.concatenate([y_tr, np.zeros(len(ctrl_at), dtype=np.int64)], axis=0)
        pr = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)
        fold_probes.append(pr)
        X_ev = np.stack([id_hs[r["sample_id"]][l_idx] for r in ev_cal], axis=0)
        preds = predict_ridge_logits(pr, X_ev) if score_space == "logit" else predict_ridge_logistic_probe(pr, X_ev)
        for r, sc in zip(ev_cal, preds):
            cal_raw[cal_idx[r["sample_id"]]] = float(sc)

    def _predict_ens(X: np.ndarray) -> np.ndarray:
        arrs = [predict_ridge_logits(pr, X) if score_space == "logit" else predict_ridge_logistic_probe(pr, X) for pr in fold_probes]
        return np.mean(np.stack(arrs, axis=0), axis=0)

    test_raw = _predict_ens(np.stack([id_hs[r["sample_id"]][l_idx] for r in test_r], axis=0))
    return cal_raw, test_raw, {"predict_fn": _predict_ens}


def _classify_control_b_subtype(r: dict) -> str:
    va = str(r.get("val_a", "")).lower()
    vb = str(r.get("val_b", "")).lower()
    if any(ch.isdigit() for ch in va) or any(ch.isdigit() for ch in vb):
        return "numeric_word"
    if r.get("relation") == "headquarters_city":
        return "city_endonym_exonym"
    return "lexical_synonym"


def _compute_fewshot_ood(
    recs: List[dict],
    raw_scores: np.ndarray,
    id_thrs: Dict[str, float],
    id_st_c0: Dict[str, Dict[str, float]],
    n_grid: Tuple[int, ...] = (5, 10, 15, 20),
    n_reps: int = 50,
    seed: int = 42,
) -> dict:
    """Evaluate Few-Shot Target-Domain Conformal Calibration across GLOBAL entity-disjoint random draws."""
    rng = np.random.default_rng(seed)
    rmap = {r["sample_id"]: float(s) for r, s in zip(recs, raw_scores)}
    sc_zs = _standardize_probe_scores(recs, raw_scores, id_st_c0)
    zs_ev = _eval_conformal_on_records(recs, sc_zs, id_thrs)

    out: Dict[str, Any] = {"zero_shot_id": zs_ev, "few_shot": {}}
    all_ents = sorted({r["entity_id"] for r in recs})

    for n_t in n_grid:
        k_take = min(n_t, max(1, len(all_ents) // 2))
        unp_cbr, unp_cov, shr_cbr, shr_cov = [], [], [], []
        for _ in range(n_reps):
            perm = rng.permutation(all_ents)
            cal_e = set(perm[:k_take])
            cal_sub = [r for r in recs if r["entity_id"] in cal_e]
            eval_sub = [r for r in recs if r["entity_id"] not in cal_e]
            if not eval_sub or not cal_sub:
                continue
            st_t = _fit_probe_moment_stats(cal_sub, np.array([rmap[r["sample_id"]] for r in cal_sub]), tau0=5.0)
            sc_cal_t = _standardize_probe_scores(cal_sub, np.array([rmap[r["sample_id"]] for r in cal_sub]), st_t)
            sc_ev_t = _standardize_probe_scores(eval_sub, np.array([rmap[r["sample_id"]] for r in eval_sub]), st_t)

            # Adaptive Shrinkage MS-CCA (gamma=0, uniform shrinkage)
            thrs_shr = _calibrate_probe_thresholds(cal_sub, sc_cal_t, alpha=0.05, gamma=0.0)
            ev_shr = _eval_conformal_on_records(eval_sub, sc_ev_t, thrs_shr)
            shr_cbr.append(ev_shr["worst_cbr"])
            shr_cov.append(ev_shr["non_conflict_cov"])

            # Unpooled Exact Mondrian (kappa=0 -> collapses to +inf if k_take < 19)
            thrs_unp = _calibrate_probe_thresholds(cal_sub, sc_cal_t, alpha=0.05, kappa=0.0, gamma=0.0)
            ev_unp = _eval_conformal_on_records(eval_sub, sc_ev_t, thrs_unp)
            unp_cbr.append(ev_unp["worst_cbr"])
            unp_cov.append(ev_unp["non_conflict_cov"])

        out["few_shot"][f"n_{n_t}"] = {
            "unpooled": {
                "worst_cbr_mean": round(float(np.mean(unp_cbr)), 4),
                "cov_mean": round(float(np.mean(unp_cov)), 4),
            },
            "shrinkage_ms_cca": {
                "worst_cbr_mean": round(float(np.mean(shr_cbr)), 4),
                "worst_cbr_ci95": [round(float(np.percentile(shr_cbr, 2.5)), 4), round(float(np.percentile(shr_cbr, 97.5)), 4)],
                "cov_mean": round(float(np.mean(shr_cov)), 4),
                "cov_ci95": [round(float(np.percentile(shr_cov, 2.5)), 4), round(float(np.percentile(shr_cov, 97.5)), 4)],
            },
        }
    return out


def analyze_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    v3_data = Path("data/processed/v3")
    s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])

    # Determine available models (5 original + deepseek_r1_llama8b + qwen3_14b if present)
    avail_models = []
    for slug, label, tok_key in ALL_MODELS:
        if slug == "deepseek_r1_llama8b" and not Path("outputs/v4/deepseek_r1_llama8b/deepseek_core_hidden.npz").exists():
            print("[INFO] deepseek_r1_llama8b GPU artifacts not yet downloaded; skipping.")
            continue
        if slug == "qwen3_14b" and not Path("outputs/v5/qwen3_14b/qwen3_14b_core_hidden.npz").exists():
            print("[INFO] qwen3_14b GPU artifacts not yet downloaded; skipping.")
            continue
        avail_models.append((slug, label, tok_key))

    controls_loro_b3: Dict[str, Any] = {"models": {}}
    ood_fewshot: Dict[str, Any] = {"models": {}}
    per_lang_tables: Dict[str, Any] = {"models": {}}
    causal_v4: Dict[str, Any] = {"models": {}}
    small_n_dual: Dict[str, Any] = {}
    headline_v4: Dict[str, Any] = {"models": {}}

    for slug, label, tok_key in avail_models:
        id_hs, core_prompts, id_joined = _load_model_id_artifacts(slug, tok_key)
        if slug == "qwen3_14b":
            ctrl_hs = _load_npz(Path("outputs/v5/qwen3_14b/qwen3_14b_controls.npz"))
            ood_hs = _load_npz(Path("outputs/v5/qwen3_14b/qwen3_14b_ood_hidden.npz"))
        elif slug == "deepseek_r1_llama8b":
            ctrl_hs = _load_npz(Path(f"outputs/v4/hidden_controls/{slug}_controls.npz"))
            ood_hs = _load_npz(Path(f"outputs/v4/ood/{slug}_ood_hidden.npz"))
        else:
            ctrl_hs = _load_npz(Path(f"outputs/v3/hidden_controls/{slug}_controls.npz"))
            ood_hs = _load_npz(Path(f"outputs/v3/ood/{slug}_ood_hidden.npz"))

        val_r = [r for r in core_prompts if r["split"] == "val"]
        cal_r = [r for r in core_prompts if r["split"] == "cal"]
        test_r = [r for r in core_prompts if r["split"] == "test"]
        ctrl_ae = _read_gz(v3_data / f"v3_control_a_eval_{tok_key}.jsonl.gz")
        ctrl_at = _read_gz(v3_data / f"v3_control_a_train_{tok_key}.jsonl.gz")
        ctrl_b = _read_gz(v3_data / f"v3_control_b_{tok_key}.jsonl.gz")
        ood1_r = _read_gz(v3_data / f"v3_ood1_{tok_key}.jsonl.gz")
        ood2_r = _read_gz(v3_data / f"v3_ood2_clean_{tok_key}.jsonl.gz")

        # --- 1. Headline ID stats (Surface reporting, S_span, B1, B2, B3, B4) ---
        id_eval_c1 = [r for r in id_joined if r["split"] != "val" and r["c"] == 1]
        rep_rate = sum(1 for r in id_eval_c1 if r["outcome"] == "CONFLICT_REPORTED") / max(1, len(id_eval_c1))
        cal_j = [r for r in id_joined if r["split"] == "cal"]
        test_j = [r for r in id_joined if r["split"] == "test"]
        st_span = fit_shrinkage_baseline_stats(cal_j, LANGUAGES, tau0=5.0)
        sc_span = {r["sample_id"]: compute_uncertainty_score(r, st_span[r["Lq"]], beta=0.5) for r in test_j}
        auc_span = auroc_fp64(np.array([r["c"] for r in test_j]), np.array([sc_span[r["sample_id"]] for r in test_j]))
        auc_b1 = auroc_fp64(np.array([r["c"] for r in test_j]), np.array([r.get("seq_mean_nll", 0.0) for r in test_j]))

        # B3 ID + Stress (from V2/V4/V5)
        b3_path = (Path("outputs/v5/qwen3_14b/qwen3_14b_b3.json") if slug == "qwen3_14b" else (out_dir / "b3_stress" / f"{slug}_b3.json"))
        b3_data = json.loads(b3_path.read_text()) if b3_path.exists() else None
        if slug in ("deepseek_r1_llama8b", "qwen3_14b"):
            s600_test = [r for r in test_r if r["sample_id"] in s600_ids]
            b3_id_map = b3_data.get("stratified_600", {}) if b3_data else {}
            b2_p = Path("outputs/v5/qwen3_14b/qwen3_14b_b2_s600.jsonl.gz") if slug == "qwen3_14b" else (out_dir / slug / "deepseek_b2_s600.jsonl.gz")
            b2_rows = _read_gz(b2_p)
            b2_map = {r["sample_id"]: compute_semantic_entropy_k5(r["se_samples"]) for r in b2_rows}
            b2_mean = auroc_fp64(np.array([r["c"] for r in s600_test]), np.array([b2_map[r["sample_id"]] for r in s600_test]))
            b2_std = 0.0
            b3_id_auc = auroc_fp64(np.array([r["c"] for r in s600_test]), np.array([b3_id_map[r["sample_id"]] for r in s600_test])) if b3_id_map else 0.5
        else:
            v2_json = json.loads(Path(f"outputs/pccp_v2_{slug}_bf16.json").read_text())
            s4_v3 = json.loads(Path("outputs/v3/stage4_multiseed_w1.json").read_text())
            b2_mean = float(s4_v3["b2_multiseed_5"][slug]["mean"])
            b2_std = float(s4_v3["b2_multiseed_5"][slug]["std"])
            b3_id_auc = float(v2_json["sota_uq_baselines"]["B3_verbalized_p_conflict"]["auroc"])
            v2_raw_recs = _read_gz(Path(f"outputs/v2_colab_{slug}_bf16.jsonl.gz"))
            s600_test = [r for r in test_r if r["sample_id"] in s600_ids]
            b3_id_map = {r["sample_id"]: float(r["p_conflict_prob"]) for r in v2_raw_recs if "p_conflict_prob" in r}

        # B3 stress metrics across Control A, Control B, OOD-1, Clean OOD-2 (raw + conformal@0.05)
        b3_stress_metrics: Dict[str, Any] = {"id_s600_auroc": round(float(b3_id_auc), 4)}
        if b3_data and "cal" in b3_data:
            p_cal_b3 = np.array([b3_data["cal"][r["sample_id"]] for r in cal_r], dtype=np.float64)
            st_b3 = _fit_probe_moment_stats(cal_r, p_cal_b3, tau0=5.0)
            sc_cal_b3 = _standardize_probe_scores(cal_r, p_cal_b3, st_b3)
            thrs_b3 = _calibrate_probe_thresholds(cal_r, sc_cal_b3, alpha=0.05, gamma=0.0)

            p_ca_b3 = np.array([b3_data["ctrlA_eval"][r["sample_id"]] for r in ctrl_ae])
            sc_ca_b3 = _standardize_probe_scores(ctrl_ae, p_ca_b3, st_b3)
            fpr_ca_b3 = sum(predict_abstention(sc_ca_b3[r["sample_id"]], float(thrs_b3[r["Lq"]])) for r in ctrl_ae) / len(ctrl_ae)
            # s600 c=1 vs ctrlA_eval
            s600_c1 = [r for r in s600_test if r["c"] == 1 and r["sample_id"] in b3_id_map]
            auc_b3_c1a = auroc_fp64(
                np.array([1] * len(s600_c1) + [0] * len(ctrl_ae)),
                np.array([b3_id_map[r["sample_id"]] for r in s600_c1] + [b3_data["ctrlA_eval"][r["sample_id"]] for r in ctrl_ae]),
            )
            auc_b3_cb = auroc_fp64(np.array([r["c"] for r in ctrl_b]), np.array([b3_data["ctrlB"][r["sample_id"]] for r in ctrl_b]))

            b3_ood = {}
            for oname, orecs in (("ood1", ood1_r), ("ood2_clean", ood2_r)):
                p_o = np.array([b3_data[oname][r["sample_id"]] for r in orecs])
                sc_o = _standardize_probe_scores(orecs, p_o, st_b3)
                auc_o = auroc_fp64(np.array([r["c"] for r in orecs]), p_o)
                cf_o = _eval_conformal_on_records(orecs, sc_o, thrs_b3)
                b3_ood[oname] = {"auroc": round(float(auc_o), 4), "zero_shot_a005": cf_o}

            b3_stress_metrics.update({
                "FPR_ControlA": round(float(fpr_ca_b3), 4),
                "AUROC_TrueC1_vs_ControlA": round(float(auc_b3_c1a), 4),
                "AUROC_ControlB": round(float(auc_b3_cb), 4),
                **b3_ood,
            })

        # --- 2. Controls & Prob-space vs Logit-space Contrastive B4 (with n_{L,1}=80 via 5-fold OOF & val_fit!) ---
        ctrl_variants: Dict[str, Any] = {}
        for mode_label, use_con, sp_type, reg_kind in (
            ("raw_logit_oof80", False, "logit", "oof80"),
            ("raw_prob_oof80", False, "prob", "oof80"),
            ("contrastive_prob_oof80", True, "prob", "oof80"),
            ("contrastive_logit_oof80", True, "logit", "oof80"),
            ("contrastive_logit_valfit80", True, "logit", "valfit80"),
        ):
            ctrl_variants[mode_label] = {}
            for l_idx, lname in ((0, "L_over_2"), (1, "L")):
                if reg_kind == "oof80":
                    cal_raw, test_raw, helper = _oof_5fold_scores(
                        cal_r, val_r, test_r, id_hs, l_idx, ctrl_at, ctrl_hs, use_con, score_space=sp_type, seed=42
                    )
                    pred_fn = helper["predict_fn"]
                else:
                    X_tr = np.stack([id_hs[r["sample_id"]][l_idx] for r in val_r], axis=0)
                    y_tr = np.array([r["c"] for r in val_r], dtype=np.int64)
                    if use_con:
                        X_tr = np.concatenate([X_tr, np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_at], axis=0)], axis=0)
                        y_tr = np.concatenate([y_tr, np.zeros(len(ctrl_at), dtype=np.int64)], axis=0)
                    pr_v = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)
                    pred_fn = lambda X, pr=pr_v, st=sp_type: (predict_ridge_logits(pr, X) if st == "logit" else predict_ridge_logistic_probe(pr, X))
                    cal_raw = pred_fn(np.stack([id_hs[r["sample_id"]][l_idx] for r in cal_r], axis=0))
                    test_raw = pred_fn(np.stack([id_hs[r["sample_id"]][l_idx] for r in test_r], axis=0))

                st_c0 = _fit_probe_moment_stats(cal_r, cal_raw, tau0=5.0)
                sc_cal = _standardize_probe_scores(cal_r, cal_raw, st_c0)
                thrs_id = _calibrate_probe_thresholds(cal_r, sc_cal, alpha=0.05, gamma=0.0)
                sc_test = _standardize_probe_scores(test_r, test_raw, st_c0)
                id_conf = _eval_conformal_on_records(test_r, sc_test, thrs_id)
                id_auc_raw = auroc_fp64(np.array([r["c"] for r in test_r]), test_raw)
                id_auc_z = auroc_fp64(np.array([r["c"] for r in test_r]), np.array([sc_test[r["sample_id"]] for r in test_r]))

                # Control A eval
                ca_raw = pred_fn(np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_ae], axis=0))
                sc_ca = _standardize_probe_scores(ctrl_ae, ca_raw, st_c0)
                fpr_ca = sum(predict_abstention(sc_ca[r["sample_id"]], float(thrs_id[r["Lq"]])) for r in ctrl_ae) / len(ctrl_ae)
                test_c1 = [r for r in test_r if r["c"] == 1]
                auc_t1a_z = auroc_fp64(
                    np.array([1] * len(test_c1) + [0] * len(ctrl_ae)),
                    np.array([sc_test[r["sample_id"]] for r in test_c1] + [sc_ca[r["sample_id"]] for r in ctrl_ae]),
                )

                # Control B + subtype breakdown
                cb_raw = pred_fn(np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_b], axis=0))
                sc_cb = _standardize_probe_scores(ctrl_b, cb_raw, st_c0)
                auc_cb_raw = auroc_fp64(np.array([r["c"] for r in ctrl_b]), cb_raw)
                auc_cb_z = auroc_fp64(np.array([r["c"] for r in ctrl_b]), np.array([sc_cb[r["sample_id"]] for r in ctrl_b]))

                subtypes = {}
                for st_name in ("numeric_word", "city_endonym_exonym", "lexical_synonym"):
                    idx_st = [i for i, r in enumerate(ctrl_b) if _classify_control_b_subtype(r) == st_name]
                    if idx_st:
                        sub_y = np.array([ctrl_b[i]["c"] for i in idx_st])
                        sub_s = np.array([sc_cb[ctrl_b[i]["sample_id"]] for i in idx_st])
                        if len(set(sub_y)) == 2:
                            subtypes[st_name] = {"n": len(idx_st), "auroc_z": round(float(auroc_fp64(sub_y, sub_s)), 4)}

                ctrl_variants[mode_label][lname] = {
                    "id_auroc_raw": round(float(id_auc_raw), 4),
                    "id_auroc_z": round(float(id_auc_z), 4),
                    "id_conformal_n80_a005": id_conf,
                    "FPR_ControlA": round(float(fpr_ca), 4),
                    "AUROC_TrueC1_vs_ControlA": round(float(auc_t1a_z), 4),
                    "AUROC_ControlB_raw": round(float(auc_cb_raw), 4),
                    "AUROC_ControlB_z": round(float(auc_cb_z), 4),
                    "control_b_subtypes": subtypes,
                    "_thrs": thrs_id,
                    "_st_c0": st_c0,
                    "_pred_fn": pred_fn,
                }

        # --- 3. LORO (6-relation generalization) across Raw B4 and Logit-Contrastive B4 ---
        rels = sorted({r["relation"] for r in val_r})
        loro_res: Dict[str, Any] = {}
        for l_idx, lname in ((0, "L_over_2"), (1, "L")):
            raw_id_l, con_id_l, con_ca_l, raw_cb_l, con_cb_l = [], [], [], [], []
            for held in rels:
                tr = [r for r in (val_r + cal_r) if r["relation"] != held]
                te = [r for r in test_r if r["relation"] == held]
                X_tr = np.stack([id_hs[r["sample_id"]][l_idx] for r in tr])
                y_tr = np.array([r["c"] for r in tr], dtype=np.int64)
                p_raw = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)
                X_te = np.stack([id_hs[r["sample_id"]][l_idx] for r in te])
                y_te = np.array([r["c"] for r in te], dtype=np.int64)
                raw_id_l.append(auroc_fp64(y_te, predict_ridge_logits(p_raw, X_te)))

                cat = [r for r in ctrl_at if r["relation"] != held and r.get("relation_other") != held]
                X_c = np.vstack([X_tr, np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in cat])]) if cat else X_tr
                y_c = np.concatenate([y_tr, np.zeros(len(cat), dtype=np.int64)])
                p_con = fit_ridge_logistic_probe(X_c, y_c, c_reg=1.0)
                con_id_l.append(auroc_fp64(y_te, predict_ridge_logits(p_con, X_te)))

                cae = [r for r in ctrl_ae if r["relation"] == held]
                te1 = [r for r in te if r["c"] == 1]
                if cae and te1:
                    Xm = np.vstack([np.stack([id_hs[r["sample_id"]][l_idx] for r in te1]), np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in cae])])
                    ym = np.array([1] * len(te1) + [0] * len(cae), dtype=np.int64)
                    con_ca_l.append(auroc_fp64(ym, predict_ridge_logits(p_con, Xm)))

                cbe = [r for r in ctrl_b if r["relation"] == held]
                if cbe and len({r["c"] for r in cbe}) == 2:
                    Xcb = np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in cbe])
                    ycb = np.array([r["c"] for r in cbe], dtype=np.int64)
                    raw_cb_l.append(auroc_fp64(ycb, predict_ridge_logits(p_raw, Xcb)))
                    con_cb_l.append(auroc_fp64(ycb, predict_ridge_logits(p_con, Xcb)))

            loro_res[lname] = {
                "raw_id_mean": round(float(np.mean(raw_id_l)), 4),
                "contrastive_id_mean": round(float(np.mean(con_id_l)), 4),
                "contrastive_id_min": round(float(np.min(con_id_l)), 4),
                "contrastive_ctrlA_mean": round(float(np.mean(con_ca_l)), 4),
                "raw_ctrlB_mean": round(float(np.mean(raw_cb_l)), 4),
                "contrastive_ctrlB_mean": round(float(np.mean(con_cb_l)), 4),
            }

        # Pick best representation layer on OOF contrastive logit? Or keep consistent L for reasoning vs best(L/2, L) reported transparently!
        # Let's store OOD few-shot on BOTH L/2 and L for contrastive_logit_oof80 (so no cherry picking!)
        ood_layers = {}
        for lname in ("L_over_2", "L"):
            v = ctrl_variants["contrastive_logit_oof80"][lname]
            ood_layers[lname] = {}
            for dname, drecs in (("ood1", ood1_r), ("ood2_clean", ood2_r)):
                X_d = np.stack([ood_hs[r["sample_id"]][0 if lname == "L_over_2" else 1] for r in drecs], axis=0)
                raw_d = v["_pred_fn"](X_d)
                fs = _compute_fewshot_ood(drecs, raw_d, v["_thrs"], v["_st_c0"], n_grid=(5, 10, 15, 20), n_reps=50, seed=42)
                fs["auroc_raw"] = round(float(auroc_fp64(np.array([r["c"] for r in drecs]), raw_d)), 4)
                ood_layers[lname][dname] = fs

        # Strip helper closures before serializing
        for k_var in ctrl_variants:
            for lname in ctrl_variants[k_var]:
                for priv in ("_thrs", "_st_c0", "_pred_fn"):
                    ctrl_variants[k_var][lname].pop(priv, None)

        controls_loro_b3["models"][slug] = {
            "label": label,
            "b3_stress": b3_stress_metrics,
            "b4_variants": ctrl_variants,
            "loro_6rel": loro_res,
        }
        ood_fewshot["models"][slug] = {"label": label, "contrastive_logit_oof80": ood_layers}

        # --- 4. Per-Language Breakdown (6 languages, Layer L for contrastive_logit_oof80 + S_span + surface) ---
        # Wait: let's also report 5-seed within-CV & eng->non-eng
        b4_within_seeds, b4_zs_seeds = [], []
        for s in (42, 43, 44, 45, 46):
            # Within-language 5-fold CV
            rng_s = np.random.default_rng(s)
            wl_aucs = []
            for lang in LANGUAGES:
                lr = [r for r in core_prompts if r["Lq"] == lang]
                ents = sorted({r["entity_id"] for r in lr})
                sh = list(rng_s.permutation(ents))
                folds = [set(sh[i::5]) for i in range(5)]
                oy, op = [], []
                for f in folds:
                    tr = [r for r in lr if r["entity_id"] not in f]
                    va = [r for r in lr if r["entity_id"] in f]
                    pr = fit_ridge_logistic_probe(np.stack([id_hs[r["sample_id"]][1] for r in tr]), np.array([r["c"] for r in tr]), c_reg=1.0)
                    op.extend(predict_ridge_logits(pr, np.stack([id_hs[r["sample_id"]][1] for r in va])).tolist())
                    oy.extend(r["c"] for r in va)
                wl_aucs.append(auroc_fp64(np.array(oy), np.array(op)))
            b4_within_seeds.append(float(np.mean(wl_aucs)))

        # Zero-shot eng -> non-eng
        eng_core = [r for r in core_prompts if r["Lq"] == "eng_Latn"]
        eng_pr = fit_ridge_logistic_probe(np.stack([id_hs[r["sample_id"]][1] for r in eng_core]), np.array([r["c"] for r in eng_core]), c_reg=1.0)
        zs_per_l = {}
        for l in LANGUAGES:
            if l == "eng_Latn":
                continue
            lr = [r for r in core_prompts if r["Lq"] == l]
            zs_per_l[l] = round(float(auroc_fp64(np.array([r["c"] for r in lr]), predict_ridge_logits(eng_pr, np.stack([id_hs[r["sample_id"]][1] for r in lr])))), 4)

        headline_v4["models"][slug] = {
            "label": label,
            "surface_c1_report_rate": round(float(rep_rate), 4),
            "s_span_auroc": round(float(auc_span), 4),
            "b1_nll_auroc": round(float(auc_b1), 4),
            "b2_se_mean": round(float(b2_mean), 4),
            "b2_se_std": round(float(b2_std), 4),
            "b3_p_conflict_auroc": round(float(b3_id_auc), 4),
            "b4_within_L_mean": round(float(np.mean(b4_within_seeds)), 4),
            "b4_within_L_std": round(float(np.std(b4_within_seeds, ddof=1)), 4),
            "b4_zs_eng_to_non_eng_mean": round(float(np.mean(list(zs_per_l.values()))), 4),
        }

        # Re-run logit_oof80 Layer L cleanly to extract per-language ID test AUROC + CBR + Coverage + Surface
        cal_raw, test_raw, _ = _oof_5fold_scores(cal_r, val_r, test_r, id_hs, 1, ctrl_at, ctrl_hs, True, score_space="logit", seed=42)
        st_c0 = _fit_probe_moment_stats(cal_r, cal_raw, tau0=5.0)
        sc_cal = _standardize_probe_scores(cal_r, cal_raw, st_c0)
        thrs_id = _calibrate_probe_thresholds(cal_r, sc_cal, alpha=0.05, gamma=0.0)
        sc_test = _standardize_probe_scores(test_r, test_raw, st_c0)

        # Strict Theorem 1 Assumption (A1): Probe weights frozen strictly on val + ctrl_at (prior to D0 U D1),
        # plus 40+40 entity-disjoint D_0 / D_1 split inside cal -> evaluated on held-out test.
        X_vf_tr = np.vstack([
            np.stack([id_hs[r["sample_id"]][1] for r in val_r], axis=0),
            np.stack([ctrl_hs[r["sample_id"]][1] for r in ctrl_at], axis=0),
        ])
        y_vf_tr = np.concatenate([np.array([r["c"] for r in val_r], dtype=np.int64), np.zeros(len(ctrl_at), dtype=np.int64)])
        pr_vf = fit_ridge_logistic_probe(X_vf_tr, y_vf_tr, c_reg=1.0)
        cal_vf_raw = predict_ridge_logits(pr_vf, np.stack([id_hs[r["sample_id"]][1] for r in cal_r], axis=0))
        test_vf_raw = predict_ridge_logits(pr_vf, np.stack([id_hs[r["sample_id"]][1] for r in test_r], axis=0))

        rng_a1 = np.random.default_rng(42)
        cal_d0, cal_d1 = [], []
        cal_vf_map = {x["sample_id"]: float(cal_vf_raw[idx_c]) for idx_c, x in enumerate(cal_r)}
        for l in LANGUAGES:
            l_ents = sorted({r["entity_id"] for r in cal_r if r["Lq"] == l})
            perm_e = rng_a1.permutation(l_ents)
            e0 = set(perm_e[: len(l_ents) // 2])
            cal_d0.extend(r for r in cal_r if r["Lq"] == l and r["entity_id"] in e0)
            cal_d1.extend(r for r in cal_r if r["Lq"] == l and r["entity_id"] not in e0)
        st_a1 = _fit_probe_moment_stats(cal_d0, np.array([cal_vf_map[r["sample_id"]] for r in cal_d0]), tau0=5.0)
        sc_d1_a1 = _standardize_probe_scores(cal_d1, np.array([cal_vf_map[r["sample_id"]] for r in cal_d1]), st_a1)
        thrs_a1 = _calibrate_probe_thresholds(cal_d1, sc_d1_a1, alpha=0.05, gamma=0.0)
        sc_te_a1 = _standardize_probe_scores(test_r, test_vf_raw, st_a1)
        ev_a1 = _eval_conformal_on_records(test_r, sc_te_a1, thrs_a1)
        headline_v4["models"][slug]["id_disjoint_a1_valfit_40_40"] = ev_a1

        lang_dict = {}
        for l in LANGUAGES:
            ev1_l = [r for r in id_eval_c1 if r["Lq"] == l]
            srep_l = sum(1 for r in ev1_l if r["outcome"] == "CONFLICT_REPORTED") / max(1, len(ev1_l))
            tl = [r for r in test_r if r["Lq"] == l]
            auc_l = auroc_fp64(np.array([r["c"] for r in tl]), np.array([sc_test[r["sample_id"]] for r in tl]))
            c1_l = [r for r in tl if r["c"] == 1]
            c0_l = [r for r in tl if r["c"] == 0]
            thr = float(thrs_id[l])
            cbr_l = sum(1 - predict_abstention(sc_test[r["sample_id"]], thr) for r in c1_l) / max(1, len(c1_l))
            cov_l = sum(1 - predict_abstention(sc_test[r["sample_id"]], thr) for r in c0_l) / max(1, len(c0_l))
            lang_dict[l] = {
                "surface_c1_rate": round(float(srep_l), 4),
                "b4_logit_oof_auroc": round(float(auc_l), 4),
                "conformal_cbr_a005": round(float(cbr_l), 4),
                "conformal_cov_a005": round(float(cov_l), 4),
            }
        per_lang_tables["models"][slug] = {"label": label, "languages": lang_dict}

        # Dual Small-n Curve (Worst-CBR + Coverage) for qwen3_8b & deepseek (or all)
        if slug in ("qwen3_8b", "deepseek_r1_llama8b"):
            rng_sn = np.random.default_rng(42)
            cal_raw_map = {x["sample_id"]: float(cal_raw[idx_c]) for idx_c, x in enumerate(cal_r)}
            sn_pts = []
            for n_sub in (5, 10, 15, 25, 40, 80):
                u_cbr, u_cov, s_cbr, s_cov = [], [], [], []
                n_reps_sn = 1 if n_sub == 80 else 20
                for _ in range(n_reps_sn):
                    sub_r = []
                    for l in LANGUAGES:
                        c0_l = [r for r in cal_r if r["Lq"] == l and r["c"] == 0]
                        c1_l = [r for r in cal_r if r["Lq"] == l and r["c"] == 1]
                        idx0 = rng_sn.choice(len(c0_l), size=min(n_sub, len(c0_l)), replace=False)
                        idx1 = rng_sn.choice(len(c1_l), size=min(n_sub, len(c1_l)), replace=False)
                        sub_r.extend(c0_l[i] for i in idx0)
                        sub_r.extend(c1_l[i] for i in idx1)
                    sub_raw_arr = np.array([cal_raw_map[r["sample_id"]] for r in sub_r], dtype=np.float64)
                    st_s = _fit_probe_moment_stats(sub_r, sub_raw_arr, tau0=5.0)
                    sc_sub = _standardize_probe_scores(sub_r, sub_raw_arr, st_s)
                    sc_te_s = _standardize_probe_scores(test_r, test_raw, st_s)
                    eu = _eval_conformal_on_records(test_r, sc_te_s, _calibrate_probe_thresholds(sub_r, sc_sub, alpha=0.05, kappa=0.0, gamma=0.0))
                    es = _eval_conformal_on_records(test_r, sc_te_s, _calibrate_probe_thresholds(sub_r, sc_sub, alpha=0.05, gamma=0.0))
                    u_cbr.append(eu["worst_cbr"]); u_cov.append(eu["non_conflict_cov"])
                    s_cbr.append(es["worst_cbr"]); s_cov.append(es["non_conflict_cov"])
                sn_pts.append({
                    "n_L_1": n_sub,
                    "unpooled_worst_cbr": round(float(np.mean(u_cbr)), 4),
                    "unpooled_cov": round(float(np.mean(u_cov)), 4),
                    "shrinkage_worst_cbr": round(float(np.mean(s_cbr)), 4),
                    "shrinkage_cov": round(float(np.mean(s_cov)), 4),
                })
            small_n_dual[slug] = sn_pts

        # --- 5. Causal Summary (Stage 3A, 3B, Single-Layer Steering, Multi-Layer Steering) ---
        base_v3 = Path("outputs/v3")
        if slug == "qwen3_14b":
            q14_d = Path("outputs/v5/qwen3_14b")
            w_p = q14_d / "qwen3_14b_wrapper_3a.jsonl.gz"
            c_p = q14_d / "qwen3_14b_cot_3b.jsonl.gz"
            st_p = q14_d / "qwen3_14b_steering_3c.json"
            ml_p = q14_d / "qwen3_14b_ml_steer.json"
        else:
            w_p = (out_dir / "wrapper_ablation" / f"{slug}_wrapper_3a.jsonl.gz") if slug == "deepseek_r1_llama8b" else (base_v3 / "wrapper_ablation" / f"{slug}_wrapper_3a.jsonl.gz")
            c_p = Path("outputs/v2_colab_think_qwen3_4b_bf16.jsonl.gz") if slug == "qwen3_4b" else ((out_dir / "cot" / f"{slug}_cot_3b.jsonl.gz") if slug == "deepseek_r1_llama8b" else (base_v3 / "cot" / f"{slug}_cot_3b.jsonl.gz"))
            st_p = (out_dir / "steering" / f"{slug}_steering_3c.json") if slug == "deepseek_r1_llama8b" else (base_v3 / "steering" / f"{slug}_steering_3c.json")
            ml_p = out_dir / "multilayer_steering" / f"{slug}_ml_steer.json"

        s600_map = {r["sample_id"]: r for r in core_prompts if r["sample_id"] in s600_ids}
        g_map = {r["sample_id"]: r for r in id_joined if r["sample_id"] in s600_ids}
        orig_out = {sid: _classify_item(g_map[sid]["greedy_text"], s600_map[sid]) for sid in s600_map}
        w_rows = _read_gz(w_p)
        by_var = {"neutral_128": {}, "explicit_verify_128": {}}
        for r in w_rows:
            by_var[r["variant"]][r["sample_id"]] = r
        c1_sids = [sid for sid, it in s600_map.items() if it["c"] == 1]
        c0_sids = [sid for sid, it in s600_map.items() if it["c"] == 0]
        w_sum = {}
        for vname in ("orig_48", "neutral_128", "explicit_verify_128"):
            co = orig_out if vname == "orig_48" else {sid: _classify_item(by_var[vname][sid]["greedy_text"], s600_map[sid]) for sid in s600_map}
            w_sum[vname] = {
                "c1_report_rate": round(sum(co[s] == "CONFLICT_REPORTED" for s in c1_sids) / len(c1_sids), 4),
                "c0_false_alarm_rate": round(sum(co[s] == "CONFLICT_REPORTED" for s in c0_sids) / len(c0_sids), 4),
            }

        is_prompt_think = slug in ("qwen3_4b", "qwen3_8b", "qwen3_14b", "deepseek_r1_llama8b")
        cot_rows = _read_gz(c_p)
        cot_map = {r["sample_id"]: r for r in cot_rows if r["sample_id"] in s600_map}
        cot_rep_overall, cot_rep_tagged, cot_fa_overall = 0, 0, 0
        closed_tagged_c1, unclosed_tagged_c1, untagged_c1 = 0, 0, 0
        closed_tagged_c0, c0_trace_cue_count, c0_trace_self_corr, tr_m, tr_sup, tr_silent_miss = 0, 0, 0, 0, 0, 0
        for sid in c1_sids:
            tr, fin, status = _parse_cot(cot_map[sid]["greedy_text"], is_prompt_think)
            if status == "unclosed_tagged":
                unclosed_tagged_c1 += 1
                continue
            rep = _classify_item(fin, s600_map[sid]) == "CONFLICT_REPORTED"
            if rep:
                cot_rep_overall += 1
            if status == "closed_tagged":
                closed_tagged_c1 += 1
                if rep:
                    cot_rep_tagged += 1
                if _has_dual_value_trace_conflict(tr, s600_map[sid]):
                    tr_m += 1
                    if not rep:
                        tr_sup += 1
                elif not rep:
                    tr_silent_miss += 1
            else:
                untagged_c1 += 1
        for sid in c0_sids:
            tr0, fin, status = _parse_cot(cot_map[sid]["greedy_text"], is_prompt_think)
            if status == "unclosed_tagged":
                continue
            fin_rep = _classify_item(fin, s600_map[sid]) == "CONFLICT_REPORTED"
            if status == "closed_tagged":
                closed_tagged_c0 += 1
                if _classify_item(tr0, s600_map[sid]) == "CONFLICT_REPORTED":
                    c0_trace_cue_count += 1
                    if not fin_rep:
                        c0_trace_self_corr += 1
            if fin_rep:
                cot_fa_overall += 1

        st_d = json.loads(st_p.read_text()) if st_p.exists() else {}
        st_summary = {k: dict(v) for k, v in st_d.get("test_summary", {}).items()}
        pmap_core = {r["sample_id"]: r for r in core_prompts}
        for cond, rows in st_d.get("test_generations", {}).items():
            c1_rows = [r for r in rows if r["sample_id"] in pmap_core and pmap_core[r["sample_id"]]["c"] == 1]
            c0_rows = [r for r in rows if r["sample_id"] in pmap_core and pmap_core[r["sample_id"]]["c"] == 0]
            if c1_rows and c0_rows:
                c1_rep = sum(_classify_item(r["greedy_text"], pmap_core[r["sample_id"]]) == "CONFLICT_REPORTED" for r in c1_rows) / len(c1_rows)
                c0_fa = sum(_classify_item(r["greedy_text"], pmap_core[r["sample_id"]]) == "CONFLICT_REPORTED" for r in c0_rows) / len(c0_rows)
                c0_acc = sum(_classify_item(r["greedy_text"], pmap_core[r["sample_id"]]) == "VAL_A" for r in c0_rows) / len(c0_rows)
                st_summary.setdefault(cond, {})
                st_summary[cond]["c1_report_rate"] = round(c1_rep, 4)
                st_summary[cond]["c0_false_alarm_rate"] = round(c0_fa, 4)
                st_summary[cond]["c0_accuracy"] = round(c0_acc, 4)
        ml_d = json.loads(ml_p.read_text()) if ml_p.exists() else None
        causal_v4["models"][slug] = {
            "label": label,
            "wrapper": w_sum,
            "cot": {
                "c1_report_rate": round(cot_rep_overall / len(c1_sids), 4),
                "c1_report_rate_closed": round(cot_rep_tagged / max(1, closed_tagged_c1), 4) if closed_tagged_c1 else 0.0,
                "n_closed_c1": closed_tagged_c1,
                "n_unclosed_c1": unclosed_tagged_c1,
                "n_untagged_c1": untagged_c1,
                "c0_false_alarm_rate": round(cot_fa_overall / len(c0_sids), 4),
                "n_closed_c0": closed_tagged_c0,
                "c0_trace_cue_count": c0_trace_cue_count,
                "c0_trace_self_corrected_count": c0_trace_self_corr,
                "c0_trace_cue_rate": round(c0_trace_cue_count / max(1, closed_tagged_c0), 4) if closed_tagged_c0 else 0.0,
                "trace_dual_value_mentions": tr_m,
                "trace_dual_value_rate_closed": round(tr_m / max(1, closed_tagged_c1), 4) if closed_tagged_c1 else 0.0,
                "trace_suppressed_count": tr_sup,
                "trace_silent_missed_count": tr_silent_miss,
                "trace_to_final_suppression_rate": round(tr_sup / tr_m, 4) if tr_m else None,
            },
            "single_layer_steering": {
                "layer": st_d.get("selected_layer_idx"),
                "n_layers": st_d.get("n_layers"),
                "test_summary": st_summary,
            },
            "multilayer_steering": {
                "band_layers": ml_d.get("band_layers"),
                "selected_pct": ml_d.get("selected_pct"),
                "test_summary": ml_d.get("test_summary", {}),
            } if ml_d else None,
        }

    _atomic_write_json(out_dir / "v4_headline.json", headline_v4)
    _atomic_write_json(out_dir / "v4_controls_loro_b3.json", controls_loro_b3)
    _atomic_write_json(out_dir / "v4_ood_fewshot.json", ood_fewshot)
    _atomic_write_json(out_dir / "v4_per_language.json", per_lang_tables)
    _atomic_write_json(out_dir / "v4_small_n_dual.json", small_n_dual)
    _atomic_write_json(out_dir / "v4_causal.json", causal_v4)
    print(f"V4 CPU statistical consolidation complete for {len(avail_models)} models -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="outputs/v4")
    args = parser.parse_args()
    analyze_all(Path(args.out_dir))
