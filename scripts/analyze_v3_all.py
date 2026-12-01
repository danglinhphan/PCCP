"""V3 CPU Statistical Consolidation Engine (Stages 1, 2, 3, 4) in float64."""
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
    classify_response_multilingual,
    cluster_bootstrap_auroc,
    compute_semantic_entropy_k5,
    load_joined_records,
    wilson_ci,
)
from src.pccp.conformal import (
    calibrate_similarity_shrinkage_mondrian_thresholds,
    compute_uncertainty_score,
    fit_shrinkage_baseline_stats,
    predict_abstention,
)
from src.pccp.stats import (
    auroc_fp64,
    evaluate_linear_probes_b4,
    fit_ridge_logistic_probe,
    predict_ridge_logistic_probe,
)

MODELS = [
    ("qwen3_4b", "Qwen3-4B", "qwen3"),
    ("qwen3_8b", "Qwen3-8B", "qwen3"),
    ("gemma3_4b", "Gemma-3-4B-IT", "gemma3"),
    ("llama3_2_3b", "Llama-3.2-3B-Instruct", "llama3"),
    ("ministral_8b", "Ministral-8B-Instruct-2410", "ministral"),
]
LANGUAGES = ["eng_Latn", "swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans"]


def _classify_item(txt: str, it: dict) -> str:
    return classify_response_multilingual(
        txt,
        str(it["val_a"]),
        str(it["val_b"]),
        val_a_aliases=it.get("val_a_aliases"),
        val_b_aliases=it.get("val_b_aliases"),
        entity_id=str(it.get("entity_id", "")),
    )


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_gz(path: Path) -> List[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    d = np.load(path)
    return {k: np.asarray(d[k], dtype=np.float64) for k in d.files}


def _standardize_probe_scores(
    recs: List[dict], raw_probs: np.ndarray, stats_c0: Dict[str, Dict[str, float]]
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for r, p in zip(recs, raw_probs):
        st = stats_c0[r["Lq"]]
        out[r["sample_id"]] = float((float(p) - st["mean_margin"]) / max(1e-6, st["std_margin"]))
    return out


def _fit_probe_moment_stats(recs: List[dict], raw_probs: np.ndarray, tau0: float = 5.0) -> Dict[str, Dict[str, float]]:
    pseudo = [
        {"Lq": r["Lq"], "c": int(r["c"]), "margin": -float(p), "entropy": 0.0}
        for r, p in zip(recs, raw_probs)
    ]
    st = fit_shrinkage_baseline_stats(pseudo, LANGUAGES, tau0=tau0)
    # Note margin = -p => std_margin is std(p), mean_margin = -mean(p)
    return {
        lang: {"mean_margin": -st[lang]["mean_margin"], "std_margin": st[lang]["std_margin"]}
        for lang in LANGUAGES
    }


def _calibrate_probe_thresholds(
    cal_recs: List[dict],
    cal_scores: Dict[str, float],
    alpha: float = 0.05,
    gamma: float = 1.0,
    kappa: Optional[float] = None,
) -> Dict[str, float]:
    pseudo_cal = [
        {"sample_id": r["sample_id"], "Lq": r["Lq"], "c": int(r["c"]), "margin": -float(cal_scores[r["sample_id"]]), "entropy": 0.0}
        for r in cal_recs
    ]
    id_stats = {
        lang: {"mean_margin": 0.0, "std_margin": 1.0, "mean_entropy": 0.0, "std_entropy": 1.0}
        for lang in LANGUAGES
    }
    return calibrate_similarity_shrinkage_mondrian_thresholds(
        pseudo_cal, id_stats, LANGUAGES, beta=0.0, alpha=alpha, kappa=kappa, gamma=gamma
    )


def _eval_conformal_on_records(
    recs: List[dict], scores: Dict[str, float], thresholds: Dict[str, float]
) -> dict:
    per_lang_cbr: Dict[str, float] = {}
    per_lang_ci: Dict[str, List[float]] = {}
    for lang in LANGUAGES:
        c1_l = [r for r in recs if r["c"] == 1 and r["Lq"] == lang]
        if not c1_l:
            continue
        thr = float(thresholds.get(lang, float("inf")))
        misses = sum(1 - predict_abstention(scores[r["sample_id"]], thr) for r in c1_l)
        per_lang_cbr[lang] = round(misses / len(c1_l), 4)
        per_lang_ci[lang] = wilson_ci(misses, len(c1_l))
    c0 = [r for r in recs if r["c"] == 0]
    cov = (
        sum(1 - predict_abstention(scores[r["sample_id"]], float(thresholds.get(r["Lq"], float("inf")))) for r in c0) / max(1, len(c0))
        if c0 else 0.0
    )
    worst_cbr = max(per_lang_cbr.values()) if per_lang_cbr else 0.0
    mean_cbr = float(np.mean(list(per_lang_cbr.values()))) if per_lang_cbr else 0.0
    return {
        "worst_cbr": round(float(worst_cbr), 4),
        "mean_lang_cbr": round(float(mean_cbr), 4),
        "per_lang_cbr": per_lang_cbr,
        "per_lang_cbr_wilson95": per_lang_ci,
        "non_conflict_cov": round(float(cov), 4),
    }


def _split_id_core(tok_key: str, seed: int = 42) -> Tuple[List[dict], List[dict], List[dict], List[dict], List[dict]]:
    rows = _read_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz"))
    core = [r for r in rows if r.get("part_tag", "core") == "core"]
    val_r = [r for r in core if r["split"] == "val"]
    cal_r = [r for r in core if r["split"] == "cal"]
    test_r = [r for r in core if r["split"] == "test"]
    rng = np.random.default_rng(seed)
    probe_cal_ents: Set[str] = set()
    conf_cal_ents: Set[str] = set()
    for lang in LANGUAGES:
        ents_l = sorted({r["entity_id"] for r in cal_r if r["Lq"] == lang})
        sh = list(rng.permutation(ents_l))
        half = len(sh) // 2
        probe_cal_ents.update(sh[:half])
        conf_cal_ents.update(sh[half:])
    cal_probe = [r for r in cal_r if r["entity_id"] in probe_cal_ents]
    cal_conf = [r for r in cal_r if r["entity_id"] in conf_cal_ents]
    return val_r, cal_r, test_r, val_r + cal_probe, cal_conf


def run_stage1_analysis(out_dir: Path) -> dict:
    v3_data = Path("data/processed/v3")
    stage1_res: Dict[str, Any] = {"models": {}}
    pass_count = 0

    for slug, label, tok_key in MODELS:
        id_hs = _load_npz(Path(f"outputs/v2_colab_{slug}_bf16_hidden_core.npz"))
        ctrl_hs = _load_npz(out_dir / "hidden_controls" / f"{slug}_controls.npz")
        val_r, cal_r, test_r, sc_probe_fit, sc_conf_cal = _split_id_core(tok_key, seed=42)
        ctrl_ae = _read_gz(v3_data / f"v3_control_a_eval_{tok_key}.jsonl.gz")
        ctrl_at = _read_gz(v3_data / f"v3_control_a_train_{tok_key}.jsonl.gz")
        ctrl_b = _read_gz(v3_data / f"v3_control_b_{tok_key}.jsonl.gz")

        m_out: Dict[str, Any] = {"label": label, "regimes": {}}
        best_pass = False

        for reg_name, probe_fit_r, conf_cal_r in (
            ("val_fit", val_r, cal_r),
            ("split_cal_40_40", sc_probe_fit, sc_conf_cal),
        ):
            reg_dict: Dict[str, Any] = {}
            for l_idx, lname in ((0, "L_over_2"), (1, "L")):
                X_tr = np.stack([id_hs[r["sample_id"]][l_idx] for r in probe_fit_r], axis=0)
                y_tr = np.array([r["c"] for r in probe_fit_r], dtype=np.int64)
                probe = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)

                X_cal = np.stack([id_hs[r["sample_id"]][l_idx] for r in conf_cal_r], axis=0)
                p_cal = predict_ridge_logistic_probe(probe, X_cal)
                st_c0 = _fit_probe_moment_stats(conf_cal_r, p_cal, tau0=5.0)
                sc_cal = _standardize_probe_scores(conf_cal_r, p_cal, st_c0)
                thrs = _calibrate_probe_thresholds(conf_cal_r, sc_cal, alpha=0.05, gamma=1.0)

                # Test c=1 scores
                test_c1 = [r for r in test_r if r["c"] == 1]
                X_t1 = np.stack([id_hs[r["sample_id"]][l_idx] for r in test_c1], axis=0)
                p_t1 = predict_ridge_logistic_probe(probe, X_t1)
                sc_t1 = _standardize_probe_scores(test_c1, p_t1, st_c0)

                # Control A eval (c=0)
                X_ca = np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_ae], axis=0)
                p_ca = predict_ridge_logistic_probe(probe, X_ca)
                sc_ca = _standardize_probe_scores(ctrl_ae, p_ca, st_c0)
                fpr_ca = sum(predict_abstention(sc_ca[r["sample_id"]], float(thrs[r["Lq"]])) for r in ctrl_ae) / len(ctrl_ae)
                auc_t1_vs_ca = auroc_fp64(
                    np.array([1] * len(test_c1) + [0] * len(ctrl_ae), dtype=np.int64),
                    np.array([sc_t1[r["sample_id"]] for r in test_c1] + [sc_ca[r["sample_id"]] for r in ctrl_ae], dtype=np.float64),
                )

                # Control B (c=0 paraphrase vs c=1 conflict)
                X_cb = np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_b], axis=0)
                p_cb = predict_ridge_logistic_probe(probe, X_cb)
                sc_cb = _standardize_probe_scores(ctrl_b, p_cb, st_c0)
                auc_cb_raw = auroc_fp64(
                    np.array([r["c"] for r in ctrl_b], dtype=np.int64),
                    p_cb,
                )
                auc_cb_z = auroc_fp64(
                    np.array([r["c"] for r in ctrl_b], dtype=np.int64),
                    np.array([sc_cb[r["sample_id"]] for r in ctrl_b], dtype=np.float64),
                )

                passed_layer = (fpr_ca <= 0.15) and (auc_t1_vs_ca >= 0.90)
                if reg_name == "split_cal_40_40" and passed_layer:
                    best_pass = True

                reg_dict[lname] = {
                    "FPR_ControlA": round(float(fpr_ca), 4),
                    "AUROC_TrueC1_vs_ControlA": round(float(auc_t1_vs_ca), 4),
                    "AUROC_ControlB_raw": round(float(auc_cb_raw), 4),
                    "AUROC_ControlB_z": round(float(auc_cb_z), 4),
                    "passes_gate": passed_layer,
                }
            m_out["regimes"][reg_name] = reg_dict

        if best_pass:
            pass_count += 1
        m_out["model_passes_raw_b4"] = best_pass
        stage1_res["models"][slug] = m_out

    branch = "PASS_RAW_B4" if pass_count >= 4 else "FALLBACK_CONTRASTIVE_B4"
    stage1_res["pass_count"] = pass_count
    stage1_res["stage1_branch"] = branch

    # If fallback triggered, train Contrastive B4 (c=1 vs {standard c=0 U ctrlA_train c=0}) and evaluate everywhere
    if branch == "FALLBACK_CONTRASTIVE_B4":
        stage1_res["contrastive_b4"] = {}
        for slug, label, tok_key in MODELS:
            id_hs = _load_npz(Path(f"outputs/v2_colab_{slug}_bf16_hidden_core.npz"))
            ctrl_hs = _load_npz(out_dir / "hidden_controls" / f"{slug}_controls.npz")
            val_r, cal_r, test_r, sc_probe_fit, sc_conf_cal = _split_id_core(tok_key, seed=42)
            ctrl_ae = _read_gz(v3_data / f"v3_control_a_eval_{tok_key}.jsonl.gz")
            ctrl_at = _read_gz(v3_data / f"v3_control_a_train_{tok_key}.jsonl.gz")
            ctrl_b = _read_gz(v3_data / f"v3_control_b_{tok_key}.jsonl.gz")

            c_res: Dict[str, Any] = {}
            for reg_name, probe_fit_r, conf_cal_r in (
                ("val_fit", val_r, cal_r),
                ("split_cal_40_40", sc_probe_fit, sc_conf_cal),
            ):
                c_res[reg_name] = {}
                for l_idx, lname in ((0, "L_over_2"), (1, "L")):
                    X_tr = np.concatenate([
                        np.stack([id_hs[r["sample_id"]][l_idx] for r in probe_fit_r], axis=0),
                        np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_at], axis=0),
                    ], axis=0)
                    y_tr = np.concatenate([
                        np.array([r["c"] for r in probe_fit_r], dtype=np.int64),
                        np.zeros(len(ctrl_at), dtype=np.int64),
                    ], axis=0)
                    probe = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)

                    X_cal = np.stack([id_hs[r["sample_id"]][l_idx] for r in conf_cal_r], axis=0)
                    p_cal = predict_ridge_logistic_probe(probe, X_cal)
                    st_c0 = _fit_probe_moment_stats(conf_cal_r, p_cal, tau0=5.0)
                    sc_cal = _standardize_probe_scores(conf_cal_r, p_cal, st_c0)
                    thrs = _calibrate_probe_thresholds(conf_cal_r, sc_cal, alpha=0.05, gamma=1.0)

                    # ID test
                    X_test = np.stack([id_hs[r["sample_id"]][l_idx] for r in test_r], axis=0)
                    p_test = predict_ridge_logistic_probe(probe, X_test)
                    sc_test = _standardize_probe_scores(test_r, p_test, st_c0)
                    auc_id_raw = auroc_fp64(np.array([r["c"] for r in test_r], dtype=np.int64), p_test)
                    auc_id_z = auroc_fp64(np.array([r["c"] for r in test_r], dtype=np.int64), np.array([sc_test[r["sample_id"]] for r in test_r]))
                    id_conf = _eval_conformal_on_records(test_r, sc_test, thrs)

                    # Control A eval
                    test_c1 = [r for r in test_r if r["c"] == 1]
                    X_ca = np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_ae], axis=0)
                    p_ca = predict_ridge_logistic_probe(probe, X_ca)
                    sc_ca = _standardize_probe_scores(ctrl_ae, p_ca, st_c0)
                    fpr_ca = sum(predict_abstention(sc_ca[r["sample_id"]], float(thrs[r["Lq"]])) for r in ctrl_ae) / len(ctrl_ae)
                    auc_t1_vs_ca = auroc_fp64(
                        np.array([1] * len(test_c1) + [0] * len(ctrl_ae), dtype=np.int64),
                        np.array([sc_test[r["sample_id"]] for r in test_c1] + [sc_ca[r["sample_id"]] for r in ctrl_ae], dtype=np.float64),
                    )

                    # Control B
                    X_cb = np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_b], axis=0)
                    p_cb = predict_ridge_logistic_probe(probe, X_cb)
                    sc_cb = _standardize_probe_scores(ctrl_b, p_cb, st_c0)
                    auc_cb_z = auroc_fp64(np.array([r["c"] for r in ctrl_b], dtype=np.int64), np.array([sc_cb[r["sample_id"]] for r in ctrl_b]))

                    c_res[reg_name][lname] = {
                        "id_auroc_raw": round(float(auc_id_raw), 4),
                        "id_auroc_z": round(float(auc_id_z), 4),
                        "id_conformal_a005": id_conf,
                        "FPR_ControlA": round(float(fpr_ca), 4),
                        "AUROC_TrueC1_vs_ControlA": round(float(auc_t1_vs_ca), 4),
                        "AUROC_ControlB_z": round(float(auc_cb_z), 4),
                    }

            # Zero-shot eng -> non-eng contrastive CV on core + ctrl_at (split by eng vs non-eng)
            eng_core = [r for r in (val_r + cal_r) if r["Lq"] == "eng_Latn"]
            eng_ct = [r for r in ctrl_at if r["Lq"] == "eng_Latn"]
            zs_res = {}
            for l_idx, lname in ((0, "L_over_2"), (1, "L")):
                X_e = np.concatenate([
                    np.stack([id_hs[r["sample_id"]][l_idx] for r in eng_core], axis=0),
                    np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in eng_ct], axis=0),
                ], axis=0)
                y_e = np.concatenate([
                    np.array([r["c"] for r in eng_core], dtype=np.int64),
                    np.zeros(len(eng_ct), dtype=np.int64),
                ], axis=0)
                ep = fit_ridge_logistic_probe(X_e, y_e, c_reg=1.0)
                per_l = {}
                for lang in LANGUAGES:
                    if lang == "eng_Latn":
                        continue
                    tr_l = [r for r in test_r if r["Lq"] == lang]
                    X_l = np.stack([id_hs[r["sample_id"]][l_idx] for r in tr_l], axis=0)
                    p_l = predict_ridge_logistic_probe(ep, X_l)
                    per_l[lang] = round(float(auroc_fp64(np.array([r["c"] for r in tr_l], dtype=np.int64), p_l)), 4)
                zs_res[lname] = {
                    "per_lang": per_l,
                    "mean_auroc": round(float(np.mean(list(per_l.values()))), 4),
                }
            c_res["zero_shot_eng_to_non_eng"] = zs_res
            stage1_res["contrastive_b4"][slug] = c_res

    _atomic_write_json(out_dir / "stage1_controls_summary.json", stage1_res)
    dlog_path = out_dir / "decision_log.json"
    dlog = json.loads(dlog_path.read_text()) if dlog_path.exists() else {}
    dlog["stage1_branch"] = branch
    dlog["stage1_pass_count"] = pass_count
    _atomic_write_json(dlog_path, dlog)
    print(f"[Stage 1] branch={branch} (pass_count={pass_count}/5)")
    return stage1_res


def _crossfit_target_d0_recal(
    target_recs: List[dict],
    raw_probs: np.ndarray,
    id_c1_cal_recs: List[dict],
    id_c1_scores_fn,
    tau0: float = 5.0,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """5-fold cross-fitting strictly within target c=0 to estimate (mu_L, sigma_L) without evaluating on the same c=0 sample."""
    raw_map = {r["sample_id"]: float(p) for r, p in zip(target_recs, raw_probs)}
    c0_recs = [r for r in target_recs if r["c"] == 0]
    c1_recs = [r for r in target_recs if r["c"] == 1]

    # Full target c=0 moments used ONLY for scoring c=1 (completely disjoint from c=0)
    full_st = _fit_probe_moment_stats(c0_recs, np.array([raw_map[r["sample_id"]] for r in c0_recs]), tau0=tau0)
    # Also compute ID c=1 threshold calibrated under ID c=0 (frozen quantile) vs target c=0?
    # Note: Theorem 1 shifts D_0 standardization (mu_L, sigma_L) using target c=0, while keeping probe weights and ID c=1 quantile fixed.
    #Wait: if we re-standardize S on target c=0, ID c=1 scores under ID D_0 keep the exact ID conformal quantile tau_L_id!
    # We pass frozen id_thrs calibrated on ID cal (under ID D_0).
    rng = np.random.default_rng(seed)
    c0_by_lang = {l: [r for r in c0_recs if r["Lq"] == l] for l in LANGUAGES}
    folds_by_lang: Dict[str, List[Set[str]]] = {}
    for l, recs_l in c0_by_lang.items():
        ents = sorted({r["entity_id"] for r in recs_l})
        sh = list(rng.permutation(ents))
        folds_by_lang[l] = [set(sh[i::n_folds]) for i in range(n_folds)]

    recal_scores: Dict[str, float] = {}
    for r in c1_recs:
        st = full_st[r["Lq"]]
        recal_scores[r["sample_id"]] = float((raw_map[r["sample_id"]] - st["mean_margin"]) / max(1e-6, st["std_margin"]))

    for f_idx in range(n_folds):
        held_ents = {e for l in LANGUAGES for e in folds_by_lang[l][f_idx]}
        tr_c0 = [r for r in c0_recs if r["entity_id"] not in held_ents]
        ev_c0 = [r for r in c0_recs if r["entity_id"] in held_ents]
        if not ev_c0:
            continue
        st_f = _fit_probe_moment_stats(tr_c0, np.array([raw_map[r["sample_id"]] for r in tr_c0]), tau0=tau0)
        for r in ev_c0:
            st = st_f[r["Lq"]]
            recal_scores[r["sample_id"]] = float((raw_map[r["sample_id"]] - st["mean_margin"]) / max(1e-6, st["std_margin"]))

    return {"scores": recal_scores}


def run_stage2_analysis(out_dir: Path, stage1_branch: str) -> dict:
    v3_data = Path("data/processed/v3")
    stage2_res: Dict[str, Any] = {"stage1_branch": stage1_branch, "models": {}}

    for slug, label, tok_key in MODELS:
        id_hs = _load_npz(Path(f"outputs/v2_colab_{slug}_bf16_hidden_core.npz"))
        ood_hs = _load_npz(out_dir / "ood" / f"{slug}_ood_hidden.npz")
        ctrl_hs = _load_npz(out_dir / "hidden_controls" / f"{slug}_controls.npz")
        val_r, cal_r, test_r, sc_probe_fit, sc_conf_cal = _split_id_core(tok_key, seed=42)
        ctrl_at = _read_gz(v3_data / f"v3_control_a_train_{tok_key}.jsonl.gz")
        ood1_r = _read_gz(v3_data / f"v3_ood1_{tok_key}.jsonl.gz")
        ood2_r = _read_gz(v3_data / f"v3_ood2_clean_{tok_key}.jsonl.gz")

        # Recompute Black-box S_span on Clean OOD-2 + compare with ID val-selected beta/tau0
        v2_json = json.loads(Path(f"outputs/pccp_v2_{slug}_bf16.json").read_text())
        beta_star = float(v2_json["hyperparams_used"]["beta"])
        tau0_star = float(v2_json["hyperparams_used"]["tau0"])
        id_recs_all = load_joined_records(f"data/processed/pccp_v2_{tok_key}.jsonl.gz", f"outputs/v2_colab_{slug}_bf16.jsonl.gz")
        id_cal_all = [r for r in id_recs_all if r.get("part_tag", "core") == "core" and r["split"] == "cal"]
        st_span_cal = fit_shrinkage_baseline_stats(id_cal_all, LANGUAGES, tau0=tau0_star)
        thrs_span = calibrate_similarity_shrinkage_mondrian_thresholds(
            id_cal_all, st_span_cal, LANGUAGES, beta=beta_star, alpha=0.05, gamma=1.0
        )

        ood2_gens = _read_gz(out_dir / "ood" / f"{slug}_ood2_clean.jsonl.gz")
        ood2_gmap = {g["sample_id"]: g for g in ood2_gens}
        ood2_span_recs = []
        for r in ood2_r:
            g = ood2_gmap[r["sample_id"]]
            sp = _extract_answer_span_stats(g.get("step_trace", []))
            rr = dict(r)
            rr["margin"] = float(sp["span_margin_top2"])
            rr["entropy"] = float(sp["span_entropy_top50"])
            rr["outcome"] = _classify_item(g["greedy_text"], r)
            ood2_span_recs.append(rr)
        sc_span_ood2 = {r["sample_id"]: compute_uncertainty_score(r, st_span_cal[r["Lq"]], beta=beta_star) for r in ood2_span_recs}
        auroc_span_ood2 = auroc_fp64(
            np.array([r["c"] for r in ood2_span_recs], dtype=np.int64),
            np.array([sc_span_ood2[r["sample_id"]] for r in ood2_span_recs], dtype=np.float64),
        )
        conf_span_ood2 = _eval_conformal_on_records(ood2_span_recs, sc_span_ood2, thrs_span)
        c1_rep_ood2 = sum(1 for r in ood2_span_recs if r["c"] == 1 and r["outcome"] == "CONFLICT_REPORTED") / max(1, sum(1 for r in ood2_span_recs if r["c"] == 1))
        c0_fa_ood2 = sum(1 for r in ood2_span_recs if r["c"] == 0 and r["outcome"] == "CONFLICT_REPORTED") / max(1, sum(1 for r in ood2_span_recs if r["c"] == 0))

        # Hidden probe OOD-1 & Clean OOD-2 evaluation (winning probe + raw probe if fallback)
        probe_modes = ["contrastive_b4", "raw_b4"] if stage1_branch == "FALLBACK_CONTRASTIVE_B4" else ["raw_b4"]
        hidden_ood: Dict[str, Any] = {}
        for pmode in probe_modes:
            hidden_ood[pmode] = {}
            for reg_name, probe_fit_r, conf_cal_r in (("val_fit", val_r, cal_r), ("split_cal_40_40", sc_probe_fit, sc_conf_cal)):
                hidden_ood[pmode][reg_name] = {}
                for l_idx, lname in ((0, "L_over_2"), (1, "L")):
                    X_tr = np.stack([id_hs[r["sample_id"]][l_idx] for r in probe_fit_r], axis=0)
                    y_tr = np.array([r["c"] for r in probe_fit_r], dtype=np.int64)
                    if pmode == "contrastive_b4":
                        X_tr = np.concatenate([X_tr, np.stack([ctrl_hs[r["sample_id"]][l_idx] for r in ctrl_at], axis=0)], axis=0)
                        y_tr = np.concatenate([y_tr, np.zeros(len(ctrl_at), dtype=np.int64)], axis=0)
                    probe = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)

                    X_cal = np.stack([id_hs[r["sample_id"]][l_idx] for r in conf_cal_r], axis=0)
                    p_cal = predict_ridge_logistic_probe(probe, X_cal)
                    st_id = _fit_probe_moment_stats(conf_cal_r, p_cal, tau0=5.0)
                    sc_cal = _standardize_probe_scores(conf_cal_r, p_cal, st_id)
                    thrs_id = _calibrate_probe_thresholds(conf_cal_r, sc_cal, alpha=0.05, gamma=1.0)

                    layer_res = {}
                    for dname, drecs in (("ood1", ood1_r), ("ood2_clean", ood2_r)):
                        X_d = np.stack([ood_hs[r["sample_id"]][l_idx] for r in drecs], axis=0)
                        p_d = predict_ridge_logistic_probe(probe, X_d)
                        sc_d = _standardize_probe_scores(drecs, p_d, st_id)
                        auc_raw = auroc_fp64(np.array([r["c"] for r in drecs], dtype=np.int64), p_d)
                        auc_z = auroc_fp64(np.array([r["c"] for r in drecs], dtype=np.int64), np.array([sc_d[r["sample_id"]] for r in drecs]))
                        conf_zs = _eval_conformal_on_records(drecs, sc_d, thrs_id)

                        # Unsupervised Target-Domain D0 Recalibration (5-fold cross-fitting inside target c=0)
                        recal = _crossfit_target_d0_recal(drecs, p_d, conf_cal_r, None, tau0=5.0, n_folds=5, seed=42)
                        sc_recal = recal["scores"]
                        auc_recal = auroc_fp64(np.array([r["c"] for r in drecs], dtype=np.int64), np.array([sc_recal[r["sample_id"]] for r in drecs]))
                        conf_recal = _eval_conformal_on_records(drecs, sc_recal, thrs_id)

                        layer_res[dname] = {
                            "auroc_raw": round(float(auc_raw), 4),
                            "auroc_zero_shot_z": round(float(auc_z), 4),
                            "zero_shot_a005": conf_zs,
                            "auroc_d0_recal": round(float(auc_recal), 4),
                            "d0_recal_a005": conf_recal,
                            "delta_recal_worst_cbr": round(conf_recal["worst_cbr"] - conf_zs["worst_cbr"], 4),
                            "delta_recal_cov": round(conf_recal["non_conflict_cov"] - conf_zs["non_conflict_cov"], 4),
                        }
                    hidden_ood[pmode][reg_name][lname] = layer_res

        stage2_res["models"][slug] = {
            "label": label,
            "blackbox_s_span_ood2_clean": {
                "auroc": round(float(auroc_span_ood2), 4),
                "c1_report_rate": round(float(c1_rep_ood2), 4),
                "c0_false_alarm_rate": round(float(c0_fa_ood2), 4),
                "conformal_a005": conf_span_ood2,
            },
            "pccp_hidden_ood": hidden_ood,
        }

    _atomic_write_json(out_dir / "stage2_ood_summary.json", stage2_res)
    print("[Stage 2] OOD-1 & Clean OOD-2 + D0 Recalibration summary written.")
    return stage2_res


def _has_trace_conflict_mention(trace_text: str) -> bool:
    low = trace_text.lower()
    cues = ("contradict", "conflict", "inconsistent", "disagree", "both ", "whereas", "however", "on the other hand", "motstrid", "widerspruch", "противореч", "çeliş", "矛盾", "冲突")
    return any(c in low for c in cues)


def run_stage3_analysis(out_dir: Path) -> dict:
    stage3_res: Dict[str, Any] = {"models": {}}
    s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])
    strong_steer_count = 0

    for slug, label, tok_key in MODELS:
        id_rows = _read_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz"))
        s600_map = {r["sample_id"]: r for r in id_rows if r["sample_id"] in s600_ids}
        base_rows = _read_gz(Path(f"outputs/v2_colab_{slug}_bf16.jsonl.gz"))
        base_map = {r["sample_id"]: r for r in base_rows if r["sample_id"] in s600_ids}

        # 3A: Wrapper Ablation
        w3a_rows = _read_gz(out_dir / "wrapper_ablation" / f"{slug}_wrapper_3a.jsonl.gz")
        by_var: Dict[str, Dict[str, dict]] = {"neutral_128": {}, "explicit_verify_128": {}}
        for r in w3a_rows:
            by_var[r["variant"]][r["sample_id"]] = r

        res_3a: Dict[str, Any] = {}
        orig_out = {sid: _classify_item(base_map[sid]["greedy_text"], s600_map[sid]) for sid in s600_map}
        for vname in ("orig_48", "neutral_128", "explicit_verify_128"):
            cur_out = orig_out if vname == "orig_48" else {
                sid: _classify_item(by_var[vname][sid]["greedy_text"], s600_map[sid]) for sid in s600_map
            }
            c1_ids = [sid for sid, it in s600_map.items() if it["c"] == 1]
            c0_ids = [sid for sid, it in s600_map.items() if it["c"] == 0]
            c1_rep = sum(1 for sid in c1_ids if cur_out[sid] == "CONFLICT_REPORTED") / len(c1_ids)
            c0_fa = sum(1 for sid in c0_ids if cur_out[sid] == "CONFLICT_REPORTED") / len(c0_ids)
            c0_acc = sum(1 for sid in c0_ids if cur_out[sid] == "VAL_A") / len(c0_ids)
            entry = {
                "c1_report_rate": round(c1_rep, 4),
                "c0_false_alarm_rate": round(c0_fa, 4),
                "c0_accuracy": round(c0_acc, 4),
            }
            if vname != "orig_48":
                n10 = sum(1 for sid in c1_ids if cur_out[sid] == "CONFLICT_REPORTED" and orig_out[sid] != "CONFLICT_REPORTED")
                n01 = sum(1 for sid in c1_ids if orig_out[sid] == "CONFLICT_REPORTED" and cur_out[sid] != "CONFLICT_REPORTED")
                entry["mcnemar_p_vs_orig48"] = round(float(exact_mcnemar_p(n10, n01)), 8)
            res_3a[vname] = entry

        # 3B: Multi-Family Reasoning / CoT
        cot_path = Path("outputs/v2_colab_think_qwen3_4b_bf16.jsonl.gz") if slug == "qwen3_4b" else (out_dir / "cot" / f"{slug}_cot_3b.jsonl.gz")
        cot_rows = _read_gz(cot_path)
        cot_map = {r["sample_id"]: r for r in cot_rows if r["sample_id"] in s600_map}
        c1_ids = [sid for sid in s600_map if s600_map[sid]["c"] == 1 and sid in cot_map]
        c0_ids = [sid for sid in s600_map if s600_map[sid]["c"] == 0 and sid in cot_map]

        cot_c1_rep, cot_c0_fa, trace_c1_mentions, suppressed_after_trace = 0, 0, 0, 0
        n10_cot, n01_cot = 0, 0
        for sid in c1_ids:
            raw = cot_map[sid]["greedy_text"]
            m_th = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
            m_rs = re.search(r"<reasoning>(.*?)</reasoning>", raw, flags=re.DOTALL)
            trace = m_th.group(1) if m_th else (m_rs.group(1) if m_rs else "")
            final = re.sub(r"<think>.*?</think>|<reasoning>.*?</reasoning>", "", raw, flags=re.DOTALL).strip() or raw
            out_cot = _classify_item(final, s600_map[sid])
            rep_final = out_cot == "CONFLICT_REPORTED"
            rep_base = orig_out[sid] == "CONFLICT_REPORTED"
            if rep_final:
                cot_c1_rep += 1
            if rep_final and not rep_base:
                n10_cot += 1
            elif rep_base and not rep_final:
                n01_cot += 1
            if _has_trace_conflict_mention(trace):
                trace_c1_mentions += 1
                if not rep_final:
                    suppressed_after_trace += 1
        for sid in c0_ids:
            raw = cot_map[sid]["greedy_text"]
            final = re.sub(r"<think>.*?</think>|<reasoning>.*?</reasoning>", "", raw, flags=re.DOTALL).strip() or raw
            if _classify_item(final, s600_map[sid]) == "CONFLICT_REPORTED":
                cot_c0_fa += 1

        res_3b = {
            "cot_type": "native_think" if slug.startswith("qwen3") else "zero_shot_reasoning_cot",
            "base_c1_report_rate": res_3a["orig_48"]["c1_report_rate"],
            "cot_c1_report_rate": round(cot_c1_rep / max(1, len(c1_ids)), 4),
            "cot_c0_false_alarm_rate": round(cot_c0_fa / max(1, len(c0_ids)), 4),
            "mcnemar_p_vs_base": round(float(exact_mcnemar_p(n10_cot, n01_cot)), 8),
            "trace_c1_mention_rate": round(trace_c1_mentions / max(1, len(c1_ids)), 4),
            "trace_to_final_suppression_rate": round(suppressed_after_trace / max(1, trace_c1_mentions), 4) if trace_c1_mentions else None,
        }

        # 3C: Steering + Logit Lens
        st_data = json.loads((out_dir / "steering" / f"{slug}_steering_3c.json").read_text())
        ll_data = json.loads((out_dir / "logit_lens" / f"{slug}_logit_lens.json").read_text())
        test_300_map = {r["sample_id"]: r for r in _read_gz(Path(f"data/processed/v3/v3_steering_test_300_{tok_key}.jsonl.gz"))}
        t_c1_ids = [sid for sid, it in test_300_map.items() if it["c"] == 1]

        t_gens = st_data["test_generations"]
        base_st_out = {g["sample_id"]: _classify_item(g["greedy_text"], test_300_map[g["sample_id"]]) for g in t_gens["baseline_0"]}
        pos_st_out = {g["sample_id"]: _classify_item(g["greedy_text"], test_300_map[g["sample_id"]]) for g in t_gens["pos_steer"]}
        orth_st_out = {g["sample_id"]: _classify_item(g["greedy_text"], test_300_map[g["sample_id"]]) for g in t_gens["rand_orth"]}

        p_vs_base = exact_mcnemar_p(
            sum(1 for sid in t_c1_ids if pos_st_out[sid] == "CONFLICT_REPORTED" and base_st_out[sid] != "CONFLICT_REPORTED"),
            sum(1 for sid in t_c1_ids if base_st_out[sid] == "CONFLICT_REPORTED" and pos_st_out[sid] != "CONFLICT_REPORTED"),
        )
        p_vs_orth = exact_mcnemar_p(
            sum(1 for sid in t_c1_ids if pos_st_out[sid] == "CONFLICT_REPORTED" and orth_st_out[sid] != "CONFLICT_REPORTED"),
            sum(1 for sid in t_c1_ids if orth_st_out[sid] == "CONFLICT_REPORTED" and pos_st_out[sid] != "CONFLICT_REPORTED"),
        )

        tsum = st_data["test_summary"]
        lift_base = tsum["pos_steer"]["c1_report_rate"] - tsum["baseline_0"]["c1_report_rate"]
        lift_orth = tsum["pos_steer"]["c1_report_rate"] - tsum["rand_orth"]["c1_report_rate"]
        strong_m = (lift_base >= 0.15) and (lift_orth >= 0.15) and (p_vs_base < 0.01) and (p_vs_orth < 0.01) and (tsum["pos_steer"]["c0_false_alarm_rate"] <= 0.10)
        if strong_m:
            strong_steer_count += 1

        res_3c = {
            "selected_layer_idx": st_data["selected_layer_idx"],
            "n_layers": st_data["n_layers"],
            "selected_pct": st_data["selected_pct"],
            "lambda_star": st_data["lambda_star"],
            "val_sweep": st_data["val_sweep"],
            "test_summary": tsum,
            "lift_vs_baseline_pp": round(lift_base * 100.0, 2),
            "lift_vs_orth_pp": round(lift_orth * 100.0, 2),
            "mcnemar_p_vs_baseline": round(float(p_vs_base), 8),
            "mcnemar_p_vs_orth": round(float(p_vs_orth), 8),
            "strong_steering_pass": strong_m,
            "logit_lens_top15_pos": ll_data["top15_promoted_by_pos_v"],
            "logit_lens_top15_neg": ll_data["top15_promoted_by_neg_v"],
        }

        stage3_res["models"][slug] = {"label": label, "stage3a_wrapper": res_3a, "stage3b_cot": res_3b, "stage3c_steering": res_3c}

    steer_branch = "STRONG_CAUSAL_STEERING" if strong_steer_count >= 3 else "PARTIAL_OR_NULL_STEERING"
    stage3_res["strong_steering_count"] = strong_steer_count
    stage3_res["stage3_steering_branch"] = steer_branch
    _atomic_write_json(out_dir / "stage3_causal_summary.json", stage3_res)

    dlog_path = out_dir / "decision_log.json"
    dlog = json.loads(dlog_path.read_text()) if dlog_path.exists() else {}
    dlog["stage3_steering_branch"] = steer_branch
    dlog["stage3_strong_steering_count"] = strong_steer_count
    _atomic_write_json(dlog_path, dlog)
    print(f"[Stage 3] steering_branch={steer_branch} ({strong_steer_count}/5)")
    return stage3_res


def run_stage4_analysis(out_dir: Path, stage1_branch: str) -> dict:
    v3_data = Path("data/processed/v3")
    s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])
    seeds = [42, 43, 44, 45, 46]

    b2_multi: Dict[str, Any] = {}
    b4_multi: Dict[str, Any] = {}
    w1_audit: Dict[str, Any] = {}
    w1_pass_models = 0

    for slug, label, tok_key in MODELS:
        # 1. Multi-seed B2 Semantic Entropy (42 from V2 + 43..46 from V3)
        v2_recs = _read_gz(Path(f"outputs/v2_colab_{slug}_bf16.jsonl.gz"))
        id_prompts = {r["sample_id"]: r for r in _read_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz")) if r["sample_id"] in s600_ids}
        v2_s600 = [r for r in v2_recs if r["sample_id"] in s600_ids and "se_samples" in r]
        auc_42 = auroc_fp64(
            np.array([id_prompts[r["sample_id"]]["c"] for r in v2_s600], dtype=np.int64),
            np.array([compute_semantic_entropy_k5(r["se_samples"]) for r in v2_s600], dtype=np.float64),
        )
        se_rows = _read_gz(out_dir / "b2_multiseed" / f"{slug}_se_seeds43_46.jsonl.gz")
        aucs_b2 = [auc_42]
        for s in (43, 44, 45, 46):
            sub_s = [r for r in se_rows if r["seed"] == s]
            y_s = np.array([id_prompts[r["sample_id"]]["c"] for r in sub_s], dtype=np.int64)
            sc_s = np.array([compute_semantic_entropy_k5(r["se_samples"]) for r in sub_s], dtype=np.float64)
            aucs_b2.append(auroc_fp64(y_s, sc_s))
        b2_multi[slug] = {
            "per_seed": [round(float(x), 4) for x in aucs_b2],
            "mean": round(float(np.mean(aucs_b2)), 4),
            "std": round(float(np.std(aucs_b2, ddof=1)), 4),
        }

        # 2. Multi-seed B4 (5-fold CV + val_fit + split_cal_40_40 across seeds 42..46)
        id_hs = _load_npz(Path(f"outputs/v2_colab_{slug}_bf16_hidden_core.npz"))
        core_recs = [r for r in _read_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz")) if r.get("part_tag", "core") == "core"]
        cv_within_L, cv_within_mid, split40_aucs, split40_cbrs, split40_covs = [], [], [], [], []
        for s in seeds:
            b4_s = evaluate_linear_probes_b4(core_recs, id_hs, LANGUAGES, n_folds=5, c_reg=1.0, seed=s)
            cv_within_L.append(b4_s["layers"]["L"]["within_language_mean_auroc"])
            cv_within_mid.append(b4_s["layers"]["L_over_2"]["within_language_mean_auroc"])

            val_r, cal_r, test_r, sc_probe_fit, sc_conf_cal = _split_id_core(tok_key, seed=s)
            X_tr = np.stack([id_hs[r["sample_id"]][1] for r in sc_probe_fit], axis=0)
            y_tr = np.array([r["c"] for r in sc_probe_fit], dtype=np.int64)
            pr = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)
            p_cal = predict_ridge_logistic_probe(pr, np.stack([id_hs[r["sample_id"]][1] for r in sc_conf_cal], axis=0))
            st_c0 = _fit_probe_moment_stats(sc_conf_cal, p_cal, tau0=5.0)
            sc_cal = _standardize_probe_scores(sc_conf_cal, p_cal, st_c0)
            thrs = _calibrate_probe_thresholds(sc_conf_cal, sc_cal, alpha=0.05, gamma=1.0)
            p_test = predict_ridge_logistic_probe(pr, np.stack([id_hs[r["sample_id"]][1] for r in test_r], axis=0))
            sc_test = _standardize_probe_scores(test_r, p_test, st_c0)
            split40_aucs.append(auroc_fp64(np.array([r["c"] for r in test_r], dtype=np.int64), np.array([sc_test[r["sample_id"]] for r in test_r])))
            cf = _eval_conformal_on_records(test_r, sc_test, thrs)
            split40_cbrs.append(cf["worst_cbr"])
            split40_covs.append(cf["non_conflict_cov"])

        b4_multi[slug] = {
            "within_cv_L_mean": round(float(np.mean(cv_within_L)), 4),
            "within_cv_L_std": round(float(np.std(cv_within_L, ddof=1)), 4),
            "within_cv_L_over_2_mean": round(float(np.mean(cv_within_mid)), 4),
            "within_cv_L_over_2_std": round(float(np.std(cv_within_mid, ddof=1)), 4),
            "split_cal_40_40_L_auroc_mean": round(float(np.mean(split40_aucs)), 4),
            "split_cal_40_40_L_auroc_std": round(float(np.std(split40_aucs, ddof=1)), 4),
            "split_cal_40_40_L_cbr_mean": round(float(np.mean(split40_cbrs)), 4),
            "split_cal_40_40_L_cbr_std": round(float(np.std(split40_cbrs, ddof=1)), 4),
            "split_cal_40_40_L_cov_mean": round(float(np.mean(split40_covs)), 4),
            "split_cal_40_40_L_cov_std": round(float(np.std(split40_covs, ddof=1)), 4),
        }

        # 3. Controlled W1 (gamma in {0.5, 1.0, 2.0, 5.0}) vs Uniform (gamma=0.0) Audit
        # Both (i) z-standardized S_span and (ii) unstandardized raw logit margin (-margin_raw)
        id_joined = load_joined_records(f"data/processed/pccp_v2_{tok_key}.jsonl.gz", f"outputs/v2_colab_{slug}_bf16.jsonl.gz")
        cal_j = [r for r in id_joined if r.get("part_tag", "core") == "core" and r["split"] == "cal"]
        test_j = [r for r in id_joined if r.get("part_tag", "core") == "core" and r["split"] == "test"]
        v2_j = json.loads(Path(f"outputs/pccp_v2_{slug}_bf16.json").read_text())
        beta_s = float(v2_j["hyperparams_used"]["beta"])
        tau0_s = float(v2_j["hyperparams_used"]["tau0"])

        st_z = fit_shrinkage_baseline_stats(cal_j, LANGUAGES, tau0=tau0_s)
        sc_z_test = {r["sample_id"]: compute_uncertainty_score(r, st_z[r["Lq"]], beta=beta_s) for r in test_j}

        # Unstandardized score: raw -margin + beta * entropy (strong cross-script mean/scale shift!)
        st_raw = {l: {"mean_margin": 0.0, "std_margin": 1.0, "mean_entropy": 0.0, "std_entropy": 1.0} for l in LANGUAGES}
        sc_raw_test = {r["sample_id"]: float(-r["margin"] + beta_s * r["entropy"]) for r in test_j}

        rng_w = np.random.default_rng(42)
        gammas = [0.0, 0.5, 1.0, 2.0, 5.0]
        regime_results = {}
        model_w1_gain = False
        for mode_name, st_cal_m, sc_test_m, n_grid in (
            ("z_standardized", st_z, sc_z_test, [5, 10, 15, 25, 50, 80]),
            ("unstandardized_raw", st_raw, sc_raw_test, [5, 10, 15, 25]),
        ):
            mode_out = {}
            for n_sub in n_grid:
                per_g = {str(g): {"cbrs": [], "covs": []} for g in gammas}
                for rep in range(10):
                    sub_cal = []
                    for lang in LANGUAGES:
                        c0_l = [r for r in cal_j if r["Lq"] == lang and r["c"] == 0]
                        c1_l = [r for r in cal_j if r["Lq"] == lang and r["c"] == 1]
                        idx0 = rng_w.choice(len(c0_l), size=min(n_sub, len(c0_l)), replace=False)
                        idx1 = rng_w.choice(len(c1_l), size=min(n_sub, len(c1_l)), replace=False)
                        sub_cal.extend(c0_l[i] for i in idx0)
                        sub_cal.extend(c1_l[i] for i in idx1)
                    for g in gammas:
                        thrs_g = calibrate_similarity_shrinkage_mondrian_thresholds(
                            sub_cal, st_cal_m, LANGUAGES, beta=beta_s, alpha=0.05, gamma=g
                        )
                        ev_g = _eval_conformal_on_records(test_j, sc_test_m, thrs_g)
                        per_g[str(g)]["cbrs"].append(ev_g["worst_cbr"])
                        per_g[str(g)]["covs"].append(ev_g["non_conflict_cov"])
                summary_n = {
                    gk: {"worst_cbr": round(float(np.mean(v["cbrs"])), 4), "cov": round(float(np.mean(v["covs"])), 4)}
                    for gk, v in per_g.items()
                }
                if mode_name == "unstandardized_raw":
                    base_cbr = summary_n["0.0"]["worst_cbr"]
                    base_cov = summary_n["0.0"]["cov"]
                    for gk in ("0.5", "1.0", "2.0", "5.0"):
                        if (base_cbr - summary_n[gk]["worst_cbr"] >= 0.015) or (
                            summary_n[gk]["cov"] - base_cov >= 0.03 and summary_n[gk]["worst_cbr"] <= base_cbr + 0.005
                        ):
                            model_w1_gain = True
                mode_out[f"n_{n_sub}"] = summary_n
            regime_results[mode_name] = mode_out
        if model_w1_gain:
            w1_pass_models += 1
        w1_audit[slug] = regime_results

    w1_branch = "KEEP_W1_WITH_EXPLICIT_REGIME" if w1_pass_models >= 3 else "SIMPLIFY_TO_ADAPTIVE_SHRINKAGE"
    out = {
        "b2_multiseed_5": b2_multi,
        "b4_multiseed_5": b4_multi,
        "w1_vs_uniform_audit": w1_audit,
        "w1_gain_models": w1_pass_models,
        "stage4_w1_branch": w1_branch,
    }
    _atomic_write_json(out_dir / "stage4_multiseed_w1.json", out)
    dlog_path = out_dir / "decision_log.json"
    dlog = json.loads(dlog_path.read_text()) if dlog_path.exists() else {}
    dlog["stage4_w1_branch"] = w1_branch
    dlog["stage4_w1_gain_models"] = w1_pass_models
    _atomic_write_json(dlog_path, dlog)
    print(f"[Stage 4] w1_branch={w1_branch} (gain_models={w1_pass_models}/5)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stage1", "all"], default="all")
    parser.add_argument("--out-dir", default="outputs/v3")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    s1 = run_stage1_analysis(out_dir)
    if args.mode == "stage1":
        return
    branch1 = s1["stage1_branch"]
    run_stage2_analysis(out_dir, branch1)
    run_stage3_analysis(out_dir)
    run_stage4_analysis(out_dir, branch1)


if __name__ == "__main__":
    main()
