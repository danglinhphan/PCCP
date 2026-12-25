"""V5 Algorithmic Breakthrough Engine (CPU float64).
Evaluates across all available models (6 existing + Qwen3-14B once downloaded):
  1. Multi-Depth [L/2, L] Logit-Contrastive Probe vs single-layer L/2 and L probes
     with val-tuned L2 regularization, OOF-80 conformal calibration, Control A/B,
     6-relation LORO, OOD-1, and Clean OOD-2.
  2. Global Entity-Disjoint Few-Shot L2-Anchored Linear-Head Adaptation + Shrinkage MS-CCA
     on OOD-1 (hyperparameter validation) and Clean OOD-2 (held-out natural benchmark),
     comparing Frozen Probe vs 5-Fold Cross-Fitted Adaptation vs Exact 5+5 Split Adaptation.
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import minimize

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.analyze_v3_all import (
    LANGUAGES,
    _atomic_write_json,
    _calibrate_probe_thresholds,
    _classify_item,
    _eval_conformal_on_records,
    _fit_probe_moment_stats,
    _load_npz,
    _read_gz,
    _standardize_probe_scores,
)
from scripts.analyze_v4_all import (
    _classify_control_b_subtype,
    _load_model_id_artifacts,
)
from src.pccp.conformal import predict_abstention
from src.pccp.stats import auroc_fp64, fit_ridge_logistic_probe, predict_ridge_logits

V5_MODELS: List[Tuple[str, str, str]] = [
    ("qwen3_4b", "Qwen3-4B", "qwen3"),
    ("qwen3_8b", "Qwen3-8B", "qwen3"),
    ("qwen3_14b", "Qwen3-14B", "qwen3"),
    ("deepseek_r1_llama8b", "DeepSeek-R1-Llama-8B", "llama3"),
    ("gemma3_4b", "Gemma-3-4B-IT", "gemma3"),
    ("llama3_2_3b", "Llama-3.2-3B-Instruct", "llama3"),
    ("ministral_8b", "Ministral-8B-Instruct-2410", "ministral"),
]


def _extract_feature_matrix(
    hs_dict: Dict[str, np.ndarray], records: List[dict], feat_kind: str
) -> np.ndarray:
    """Build (N, D) float64 feature matrix for L/2, L, or concatenated [L/2, L]."""
    if feat_kind == "L_over_2":
        return np.stack([hs_dict[r["sample_id"]][0] for r in records], axis=0).astype(np.float64)
    if feat_kind == "L":
        return np.stack([hs_dict[r["sample_id"]][1] for r in records], axis=0).astype(np.float64)
    if feat_kind == "multi_L2_L":
        return np.stack(
            [np.concatenate([hs_dict[r["sample_id"]][0], hs_dict[r["sample_id"]][1]], axis=0) for r in records],
            axis=0,
        ).astype(np.float64)
    raise ValueError(f"Unknown feat_kind: {feat_kind}")


def _load_v5_model_hidden_and_prompts(
    slug: str, tok_key: str
) -> Optional[Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], List[dict]]]:
    """Load ID, Controls, OOD hidden states + core prompts if model artifacts exist."""
    v3_data = Path("data/processed/v3")
    if slug == "qwen3_14b":
        q14_dir = Path("outputs/v5/qwen3_14b")
        core_p = q14_dir / "qwen3_14b_core_hidden.npz"
        ctrl_p = q14_dir / "qwen3_14b_controls.npz"
        ood_p = q14_dir / "qwen3_14b_ood_hidden.npz"
        if not (core_p.exists() and ctrl_p.exists() and ood_p.exists()):
            return None
        id_hs = _load_npz(core_p)
        ctrl_hs = _load_npz(ctrl_p)
        ood_hs = _load_npz(ood_p)
        core_prompts = [r for r in _read_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz")) if r.get("part_tag", "core") == "core"]
        return id_hs, ctrl_hs, ood_hs, core_prompts

    if slug == "deepseek_r1_llama8b":
        core_p = Path("outputs/v4/deepseek_r1_llama8b/deepseek_core_hidden.npz")
        if not core_p.exists():
            return None
        id_hs, core_prompts, _ = _load_model_id_artifacts(slug, tok_key)
        ctrl_hs = _load_npz(Path(f"outputs/v4/hidden_controls/{slug}_controls.npz"))
        ood_hs = _load_npz(Path(f"outputs/v4/ood/{slug}_ood_hidden.npz"))
        return id_hs, ctrl_hs, ood_hs, core_prompts

    id_hs, core_prompts, _ = _load_model_id_artifacts(slug, tok_key)
    ctrl_hs = _load_npz(Path(f"outputs/v3/hidden_controls/{slug}_controls.npz"))
    ood_hs = _load_npz(Path(f"outputs/v3/ood/{slug}_ood_hidden.npz"))
    return id_hs, ctrl_hs, ood_hs, core_prompts


def _tune_c_reg_on_val(
    val_r: List[dict],
    ctrl_at: List[dict],
    id_hs: Dict[str, np.ndarray],
    ctrl_hs: Dict[str, np.ndarray],
    feat_kind: str,
    c_grid: Tuple[float, ...] = (0.05, 0.1, 0.5, 1.0),
) -> Tuple[float, Dict[str, float]]:
    """Select Ridge L2 inverse penalty c_reg strictly via 5-fold entity-grouped CV on val + ctrl_at."""
    rng = np.random.default_rng(42)
    val_ents = sorted({r["entity_id"] for r in val_r})
    shuf = list(rng.permutation(val_ents))
    folds = [set(shuf[i::5]) for i in range(5)]

    ctrl_ents = sorted({r["entity_id"] for r in ctrl_at})
    shuf_c = list(rng.permutation(ctrl_ents))
    ctrl_folds = [set(shuf_c[i::5]) for i in range(5)]

    X_val_all = _extract_feature_matrix(id_hs, val_r, feat_kind)
    X_ca_all = _extract_feature_matrix(ctrl_hs, ctrl_at, feat_kind)

    scores_by_c: Dict[str, float] = {}
    best_c, best_obj = 1.0, -1.0
    for c_reg in c_grid:
        oy_id, op_id = [], []
        oy_ca, op_ca = [], []
        for f in range(5):
            tr_idx = [i for i, r in enumerate(val_r) if r["entity_id"] not in folds[f]]
            va_idx = [i for i, r in enumerate(val_r) if r["entity_id"] in folds[f]]
            cat_tr = [i for i, r in enumerate(ctrl_at) if r["entity_id"] not in ctrl_folds[f]]
            cat_va = [i for i, r in enumerate(ctrl_at) if r["entity_id"] in ctrl_folds[f]]

            X_tr = np.vstack([X_val_all[tr_idx], X_ca_all[cat_tr]])
            y_tr = np.concatenate([
                np.array([val_r[i]["c"] for i in tr_idx], dtype=np.int64),
                np.zeros(len(cat_tr), dtype=np.int64),
            ])
            pr = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=c_reg)
            p_va = predict_ridge_logits(pr, X_val_all[va_idx])
            oy_id.extend(val_r[i]["c"] for i in va_idx)
            op_id.extend(p_va.tolist())

            va_c1_pos = [k for k, i in enumerate(va_idx) if val_r[i]["c"] == 1]
            if va_c1_pos and cat_va:
                p_ca = predict_ridge_logits(pr, X_ca_all[cat_va])
                oy_ca.extend([1] * len(va_c1_pos) + [0] * len(cat_va))
                op_ca.extend([p_va[k] for k in va_c1_pos] + p_ca.tolist())

        auc_id = auroc_fp64(np.array(oy_id), np.array(op_id))
        auc_ca = auroc_fp64(np.array(oy_ca), np.array(op_ca)) if oy_ca else auc_id
        obj = 0.5 * (auc_id + auc_ca)
        scores_by_c[str(c_reg)] = round(float(obj), 4)
        if obj > best_obj + 1e-9:
            best_obj = obj
            best_c = float(c_reg)
    return best_c, scores_by_c


def _run_oof80_contrastive(
    cal_r: List[dict],
    val_r: List[dict],
    test_r: List[dict],
    id_hs: Dict[str, np.ndarray],
    feat_kind: str,
    c_reg: float = 1.0,
    seed: int = 42,
    ctrl_at: Optional[List[dict]] = None,
    ctrl_hs: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], Callable[[np.ndarray], np.ndarray]]:
    """5-fold entity-grouped OOF probe on cal (n_{L,1}=80 > N*=61), returning fold probes & ensemble."""
    rng = np.random.default_rng(seed)
    folds_by_lang: Dict[str, List[Set[str]]] = {}
    for l in LANGUAGES:
        ents = sorted({r["entity_id"] for r in cal_r if r["Lq"] == l})
        sh = list(rng.permutation(ents))
        folds_by_lang[l] = [set(sh[i::5]) for i in range(5)]

    cal_raw = np.zeros(len(cal_r), dtype=np.float64)
    cal_idx = {r["sample_id"]: i for i, r in enumerate(cal_r)}
    use_ctrl = bool(ctrl_at) and ctrl_hs is not None
    if use_ctrl:
        assert ctrl_hs is not None and ctrl_at is not None
        X_ca_tr = _extract_feature_matrix(ctrl_hs, ctrl_at, feat_kind)
        y_ca_tr = np.zeros(len(ctrl_at), dtype=np.int64)
    fold_probes: List[Dict[str, Any]] = []

    for f_idx in range(5):
        held = {e for l in LANGUAGES for e in folds_by_lang[l][f_idx]}
        tr_cal = [r for r in cal_r if r["entity_id"] not in held]
        ev_cal = [r for r in cal_r if r["entity_id"] in held]
        tr_all = val_r + tr_cal
        X_tr = _extract_feature_matrix(id_hs, tr_all, feat_kind)
        y_tr = np.array([r["c"] for r in tr_all], dtype=np.int64)
        if use_ctrl:
            X_tr = np.vstack([X_tr, X_ca_tr])
            y_tr = np.concatenate([y_tr, y_ca_tr])
        pr = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=c_reg)
        fold_probes.append(pr)

        preds = predict_ridge_logits(pr, _extract_feature_matrix(id_hs, ev_cal, feat_kind))
        for r, sc in zip(ev_cal, preds):
            cal_raw[cal_idx[r["sample_id"]]] = float(sc)

    def _predict_ens(X: np.ndarray) -> np.ndarray:
        return np.mean(np.stack([predict_ridge_logits(pr, X) for pr in fold_probes], axis=0), axis=0)

    test_raw = _predict_ens(_extract_feature_matrix(id_hs, test_r, feat_kind))
    return cal_raw, test_raw, fold_probes, _predict_ens


def _run_loro_6rel(
    val_r: List[dict],
    cal_r: List[dict],
    test_r: List[dict],
    id_hs: Dict[str, np.ndarray],
    feat_kind: str,
    c_reg: float = 1.0,
    ctrl_at: Optional[List[dict]] = None,
    ctrl_ae: Optional[List[dict]] = None,
    ctrl_b: Optional[List[dict]] = None,
    ctrl_hs: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, float]:
    """Leave-One-Relation-Out generalization across all 6 factual relations."""
    rels = sorted({r["relation"] for r in val_r})
    id_aucs, ca_aucs, cb_aucs = [], [], []
    use_ctrl_train = bool(ctrl_at) and ctrl_hs is not None
    for held in rels:
        tr = [r for r in (val_r + cal_r) if r["relation"] != held]
        te = [r for r in test_r if r["relation"] == held]

        X_tr = _extract_feature_matrix(id_hs, tr, feat_kind)
        y_tr = np.array([r["c"] for r in tr], dtype=np.int64)
        if use_ctrl_train:
            assert ctrl_at is not None and ctrl_hs is not None
            cat = [r for r in ctrl_at if r["relation"] != held and r.get("relation_other") != held]
            if cat:
                X_tr = np.vstack([X_tr, _extract_feature_matrix(ctrl_hs, cat, feat_kind)])
                y_tr = np.concatenate([y_tr, np.zeros(len(cat), dtype=np.int64)])
        pr = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=c_reg)

        X_te = _extract_feature_matrix(id_hs, te, feat_kind)
        y_te = np.array([r["c"] for r in te], dtype=np.int64)
        id_aucs.append(auroc_fp64(y_te, predict_ridge_logits(pr, X_te)))

        if ctrl_ae is not None and ctrl_hs is not None:
            cae = [r for r in ctrl_ae if r["relation"] == held]
            te1 = [r for r in te if r["c"] == 1]
            if cae and te1:
                Xm = np.vstack([_extract_feature_matrix(id_hs, te1, feat_kind), _extract_feature_matrix(ctrl_hs, cae, feat_kind)])
                ym = np.array([1] * len(te1) + [0] * len(cae), dtype=np.int64)
                ca_aucs.append(auroc_fp64(ym, predict_ridge_logits(pr, Xm)))

        if ctrl_b is not None and ctrl_hs is not None:
            cbe = [r for r in ctrl_b if r["relation"] == held]
            if cbe and len({r["c"] for r in cbe}) == 2:
                Xcb = _extract_feature_matrix(ctrl_hs, cbe, feat_kind)
                ycb = np.array([r["c"] for r in cbe], dtype=np.int64)
                cb_aucs.append(auroc_fp64(ycb, predict_ridge_logits(pr, Xcb)))

    if not use_ctrl_train and not ca_aucs and not cb_aucs:
        return {
            "raw_id_mean": round(float(np.mean(id_aucs)), 4),
            "raw_id_min": round(float(np.min(id_aucs)), 4),
        }

    return {
        "contrastive_id_mean": round(float(np.mean(id_aucs)), 4),
        "contrastive_id_min": round(float(np.min(id_aucs)), 4),
        "contrastive_ctrlA_mean": round(float(np.mean(ca_aucs)), 4) if ca_aucs else 0.0,
        "contrastive_ctrlB_mean": round(float(np.mean(cb_aucs)), 4) if cb_aucs else 0.0,
    }


def _average_fold_probes(fold_probes: List[Dict[str, object]]) -> Dict[str, object]:
    """Compute equivalent single-probe mean, std, w, b in averaged standardized space."""
    # Because fold scalers differ slightly, store an ensemble reference directly using pooled mean/std of fold0 or raw weighted linear vector.
    # Linear combination in original space: z_f = (X - mu_f)/std_f @ w_f + b_f = X @ (w_f/std_f) + (b_f - (mu_f/std_f)@w_f)
    w_raw = np.mean(np.stack([pr["w"] / pr["std"] for pr in fold_probes], axis=0), axis=0)
    b_raw = float(np.mean([float(pr["b"]) - float(np.dot(pr["mean"] / pr["std"], pr["w"])) for pr in fold_probes]))
    mean0 = fold_probes[0]["mean"]
    std0 = fold_probes[0]["std"]
    w_eff = w_raw * std0
    b_eff = b_raw + float(np.dot(mean0, w_raw))
    return {"trivial": False, "w": w_eff, "b": b_eff, "mean": mean0, "std": std0}


def fit_anchored_logistic_head(
    X_adapt: np.ndarray,
    y_adapt: np.ndarray,
    base_probe: Dict[str, object],
    lam_anc: float = 20.0,
) -> Dict[str, object]:
    """Fit L2-anchored logistic head regularized toward frozen ID probe weights (zero target moment leakage)."""
    mean = base_probe["mean"]
    std = base_probe["std"]
    w0 = base_probe["w"]
    b0 = float(base_probe["b"])

    Xs = (np.asarray(X_adapt, dtype=np.float64) - mean) / std
    y = np.asarray(y_adapt, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return dict(base_probe)

    y_pm = np.where(y == 1, 1.0, -1.0)
    d = Xs.shape[1]

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = Xs @ w + b
        yz = y_pm * z
        dw = w - w0
        db = b - b0
        loss = float(np.sum(np.logaddexp(0.0, -yz)) + 0.5 * lam_anc * np.dot(dw, dw) + 0.05 * db * db)
        sig_neg = np.where(yz >= 0.0, np.exp(-yz) / (1.0 + np.exp(-yz)), 1.0 / (1.0 + np.exp(yz)))
        coeff = -y_pm * sig_neg
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = Xs.T @ coeff + lam_anc * dw
        grad[d] = float(np.sum(coeff)) + 0.1 * db
        return loss, grad

    x0 = np.concatenate([w0, [b0]]).astype(np.float64)
    res = minimize(_loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 120, "ftol": 1e-8})
    return {"trivial": False, "w": res.x[:d].copy(), "b": float(res.x[d]), "mean": mean, "std": std}


def _eval_fewshot_global_ood(
    recs: List[dict],
    X_all: np.ndarray,
    base_probe: Dict[str, object],
    n_entities_cal: int,
    alpha: float,
    lam_anc: float,
    n_reps: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate Frozen vs 5-Fold Cross-Fitted Adaptation vs Exact 5+5 Split on global entity-disjoint draws."""
    rng = np.random.default_rng(seed)
    all_ents = sorted({r["entity_id"] for r in recs})
    idx_map = {r["sample_id"]: i for i, r in enumerate(recs)}

    raw_frozen_all = predict_ridge_logits(base_probe, X_all)

    res_frozen = {"cbr": [], "cov": [], "auc": []}
    res_xfit = {"cbr": [], "cov": [], "auc": []}
    res_split = {"cbr": [], "cov": [], "auc": []} if n_entities_cal >= 10 else None

    for _ in range(n_reps):
        perm = rng.permutation(all_ents)
        cal_ents = list(perm[:n_entities_cal])
        eval_ents = set(perm[n_entities_cal:])
        cal_ent_set = set(cal_ents)

        cal_r = [r for r in recs if r["entity_id"] in cal_ent_set]
        ev_r = [r for r in recs if r["entity_id"] in eval_ents]
        if not ev_r or not cal_r:
            continue

        # 1. Frozen probe + Shrinkage MS-CCA
        cal_fr_raw = np.array([raw_frozen_all[idx_map[r["sample_id"]]] for r in cal_r], dtype=np.float64)
        ev_fr_raw = np.array([raw_frozen_all[idx_map[r["sample_id"]]] for r in ev_r], dtype=np.float64)
        st_fr = _fit_probe_moment_stats(cal_r, cal_fr_raw, tau0=5.0)
        sc_cal_fr = _standardize_probe_scores(cal_r, cal_fr_raw, st_fr)
        sc_ev_fr = _standardize_probe_scores(ev_r, ev_fr_raw, st_fr)
        thrs_fr = _calibrate_probe_thresholds(cal_r, sc_cal_fr, alpha=alpha, gamma=0.0)
        ev_m_fr = _eval_conformal_on_records(ev_r, sc_ev_fr, thrs_fr)
        res_frozen["cbr"].append(ev_m_fr["worst_cbr"])
        res_frozen["cov"].append(ev_m_fr["non_conflict_cov"])
        res_frozen["auc"].append(auroc_fp64(np.array([r["c"] for r in ev_r]), ev_fr_raw))

        # 2. 5-Fold Cross-Fitted Anchored Adaptation + Shrinkage MS-CCA
        n_folds = min(5, len(cal_ents))
        efolds = [set(cal_ents[i::n_folds]) for i in range(n_folds)]
        cal_xf_raw = np.zeros(len(cal_r), dtype=np.float64)
        cal_pos = {r["sample_id"]: i for i, r in enumerate(cal_r)}
        fold_heads = []
        for f in range(n_folds):
            ad_sub = [r for r in cal_r if r["entity_id"] not in efolds[f]]
            cf_sub = [r for r in cal_r if r["entity_id"] in efolds[f]]
            X_ad = X_all[[idx_map[r["sample_id"]] for r in ad_sub]]
            y_ad = np.array([r["c"] for r in ad_sub], dtype=np.int64)
            hd = fit_anchored_logistic_head(X_ad, y_ad, base_probe, lam_anc=lam_anc)
            fold_heads.append(hd)
            preds_cf = predict_ridge_logits(hd, X_all[[idx_map[r["sample_id"]] for r in cf_sub]])
            for r, p in zip(cf_sub, preds_cf):
                cal_xf_raw[cal_pos[r["sample_id"]]] = float(p)

        X_ev = X_all[[idx_map[r["sample_id"]] for r in ev_r]]
        ev_xf_raw = np.mean(np.stack([predict_ridge_logits(hd, X_ev) for hd in fold_heads], axis=0), axis=0)
        st_xf = _fit_probe_moment_stats(cal_r, cal_xf_raw, tau0=5.0)
        sc_cal_xf = _standardize_probe_scores(cal_r, cal_xf_raw, st_xf)
        sc_ev_xf = _standardize_probe_scores(ev_r, ev_xf_raw, st_xf)
        thrs_xf = _calibrate_probe_thresholds(cal_r, sc_cal_xf, alpha=alpha, gamma=0.0)
        ev_m_xf = _eval_conformal_on_records(ev_r, sc_ev_xf, thrs_xf)
        res_xfit["cbr"].append(ev_m_xf["worst_cbr"])
        res_xfit["cov"].append(ev_m_xf["non_conflict_cov"])
        res_xfit["auc"].append(auroc_fp64(np.array([r["c"] for r in ev_r]), ev_xf_raw))

        # 3. Exact Finite-Sample Split (5 entities adapt + 5 disjoint entities conformal) when n_entities_cal >= 10
        if res_split is not None:
            half = n_entities_cal // 2
            ad_ents = set(cal_ents[:half])
            cf_ents = set(cal_ents[half:])
            ad_sub = [r for r in cal_r if r["entity_id"] in ad_ents]
            cf_sub = [r for r in cal_r if r["entity_id"] in cf_ents]
            hd_sp = fit_anchored_logistic_head(
                X_all[[idx_map[r["sample_id"]] for r in ad_sub]],
                np.array([r["c"] for r in ad_sub], dtype=np.int64),
                base_probe,
                lam_anc=lam_anc,
            )
            cf_sp_raw = predict_ridge_logits(hd_sp, X_all[[idx_map[r["sample_id"]] for r in cf_sub]])
            ev_sp_raw = predict_ridge_logits(hd_sp, X_ev)
            st_sp = _fit_probe_moment_stats(cf_sub, cf_sp_raw, tau0=5.0)
            sc_cf_sp = _standardize_probe_scores(cf_sub, cf_sp_raw, st_sp)
            sc_ev_sp = _standardize_probe_scores(ev_r, ev_sp_raw, st_sp)
            thrs_sp = _calibrate_probe_thresholds(cf_sub, sc_cf_sp, alpha=alpha, gamma=0.0)
            ev_m_sp = _eval_conformal_on_records(ev_r, sc_ev_sp, thrs_sp)
            res_split["cbr"].append(ev_m_sp["worst_cbr"])
            res_split["cov"].append(ev_m_sp["non_conflict_cov"])
            res_split["auc"].append(auroc_fp64(np.array([r["c"] for r in ev_r]), ev_sp_raw))

    def _summarize(d: Dict[str, List[float]]) -> Dict[str, Any]:
        return {
            "auroc_mean": round(float(np.mean(d["auc"])), 4),
            "auroc_ci95": [round(float(np.percentile(d["auc"], 2.5)), 4), round(float(np.percentile(d["auc"], 97.5)), 4)],
            "worst_cbr_mean": round(float(np.mean(d["cbr"])), 4),
            "worst_cbr_ci95": [round(float(np.percentile(d["cbr"], 2.5)), 4), round(float(np.percentile(d["cbr"], 97.5)), 4)],
            "cov_mean": round(float(np.mean(d["cov"])), 4),
            "cov_ci95": [round(float(np.percentile(d["cov"], 2.5)), 4), round(float(np.percentile(d["cov"], 97.5)), 4)],
        }

    out = {"frozen_shrinkage": _summarize(res_frozen), "xfit_adapted_shrinkage": _summarize(res_xfit)}
    if res_split is not None:
        out["exact_split_adapted_shrinkage"] = _summarize(res_split)
    return out


def run_v5_analysis(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    v3_data = Path("data/processed/v3")

    multidepth_out: Dict[str, Any] = {"models": {}}
    ood2_adapt_out: Dict[str, Any] = {"lam_anc_selection_ood1": {}, "models": {}}
    base_probes_for_adapt: Dict[str, Tuple[Dict[str, object], Dict[str, np.ndarray], List[dict], List[dict]]] = {}

    for slug, label, tok_key in V5_MODELS:
        loaded = _load_v5_model_hidden_and_prompts(slug, tok_key)
        if loaded is None:
            print(f"[INFO] Skipping {slug} (GPU artifacts not yet present).")
            continue
        id_hs, ctrl_hs, ood_hs, core_prompts = loaded
        print(f"=== Running V5 CPU breakthrough analysis: {slug} ===", flush=True)

        val_r = [r for r in core_prompts if r["split"] == "val"]
        cal_r = [r for r in core_prompts if r["split"] == "cal"]
        test_r = [r for r in core_prompts if r["split"] == "test"]
        ctrl_ae = _read_gz(v3_data / f"v3_control_a_eval_{tok_key}.jsonl.gz")
        ctrl_at = _read_gz(v3_data / f"v3_control_a_train_{tok_key}.jsonl.gz")
        ctrl_b = _read_gz(v3_data / f"v3_control_b_{tok_key}.jsonl.gz")
        ood1_r = _read_gz(v3_data / f"v3_ood1_{tok_key}.jsonl.gz")
        ood2_r = _read_gz(v3_data / f"v3_ood2_clean_{tok_key}.jsonl.gz")

        feat_res: Dict[str, Any] = {}
        for feat_kind in ("L_over_2", "L", "multi_L2_L"):
            c_star, val_curve = _tune_c_reg_on_val(val_r, ctrl_at, id_hs, ctrl_hs, feat_kind)
            cal_raw, test_raw, fold_probes, pred_fn = _run_oof80_contrastive(
                cal_r,
                val_r,
                test_r,
                id_hs,
                feat_kind,
                c_reg=c_star,
                seed=42,
                ctrl_at=ctrl_at,
                ctrl_hs=ctrl_hs,
            )
            st_c0 = _fit_probe_moment_stats(cal_r, cal_raw, tau0=5.0)
            sc_cal = _standardize_probe_scores(cal_r, cal_raw, st_c0)
            thrs_id = _calibrate_probe_thresholds(cal_r, sc_cal, alpha=0.05, gamma=0.0)
            sc_test = _standardize_probe_scores(test_r, test_raw, st_c0)
            id_cf = _eval_conformal_on_records(test_r, sc_test, thrs_id)
            id_auc_z = auroc_fp64(np.array([r["c"] for r in test_r]), np.array([sc_test[r["sample_id"]] for r in test_r]))

            ca_raw = pred_fn(_extract_feature_matrix(ctrl_hs, ctrl_ae, feat_kind))
            sc_ca = _standardize_probe_scores(ctrl_ae, ca_raw, st_c0)
            fpr_ca = sum(predict_abstention(sc_ca[r["sample_id"]], float(thrs_id[r["Lq"]])) for r in ctrl_ae) / len(ctrl_ae)
            test_c1 = [r for r in test_r if r["c"] == 1]
            auc_t1a_z = auroc_fp64(
                np.array([1] * len(test_c1) + [0] * len(ctrl_ae)),
                np.array([sc_test[r["sample_id"]] for r in test_c1] + [sc_ca[r["sample_id"]] for r in ctrl_ae]),
            )

            cb_raw = pred_fn(_extract_feature_matrix(ctrl_hs, ctrl_b, feat_kind))
            sc_cb = _standardize_probe_scores(ctrl_b, cb_raw, st_c0)
            auc_cb_z = auroc_fp64(np.array([r["c"] for r in ctrl_b]), np.array([sc_cb[r["sample_id"]] for r in ctrl_b]))

            loro_m = _run_loro_6rel(
                val_r,
                cal_r,
                test_r,
                id_hs,
                feat_kind,
                c_reg=c_star,
                ctrl_at=ctrl_at,
                ctrl_ae=ctrl_ae,
                ctrl_b=ctrl_b,
                ctrl_hs=ctrl_hs,
            )

            ood_zs = {}
            for dname, drecs in (("ood1", ood1_r), ("ood2_clean", ood2_r)):
                d_raw = pred_fn(_extract_feature_matrix(ood_hs, drecs, feat_kind))
                sc_d = _standardize_probe_scores(drecs, d_raw, st_c0)
                ood_zs[dname] = {
                    "auroc_raw": round(float(auroc_fp64(np.array([r["c"] for r in drecs]), d_raw)), 4),
                    "zero_shot_a005": _eval_conformal_on_records(drecs, sc_d, thrs_id),
                }

            # Strict Theorem 1 Assumption (A1) check: probe weights frozen on val+ctrl_at prior to D0 U D1,
            # with strictly entity-disjoint 40+40 D_0 / D_1 sets inside cal.
            X_vf_tr = np.vstack([
                _extract_feature_matrix(id_hs, val_r, feat_kind),
                _extract_feature_matrix(ctrl_hs, ctrl_at, feat_kind),
            ])
            y_vf_tr = np.concatenate([
                np.array([r["c"] for r in val_r], dtype=np.int64),
                np.zeros(len(ctrl_at), dtype=np.int64),
            ])
            pr_vf = fit_ridge_logistic_probe(X_vf_tr, y_vf_tr, c_reg=c_star)
            cal_vf_raw = predict_ridge_logits(pr_vf, _extract_feature_matrix(id_hs, cal_r, feat_kind))
            test_vf_raw = predict_ridge_logits(pr_vf, _extract_feature_matrix(id_hs, test_r, feat_kind))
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

            feat_res[feat_kind] = {
                "val_selected_c_reg": c_star,
                "val_c_grid_obj": val_curve,
                "id_auroc_z": round(float(id_auc_z), 4),
                "id_conformal_n80_a005": id_cf,
                "id_disjoint_a1_valfit_40_40": ev_a1,
                "FPR_ControlA": round(float(fpr_ca), 4),
                "AUROC_TrueC1_vs_ControlA": round(float(auc_t1a_z), 4),
                "AUROC_ControlB_z": round(float(auc_cb_z), 4),
                "loro_6rel": loro_m,
                **ood_zs,
            }
            if feat_kind == "multi_L2_L":
                base_probes_for_adapt[slug] = (_average_fold_probes(fold_probes), ood_hs, ood1_r, ood2_r)

        multidepth_out["models"][slug] = {"label": label, "representations": feat_res}

    # --- Select lam_anc* strictly on OOD-1 across available models ---
    lam_grid = (5.0, 20.0, 50.0, 100.0)
    lam_scores: Dict[str, Dict[str, float]] = {}
    best_lam, best_cov_ood1 = 20.0, -1.0
    for lam in lam_grid:
        covs, cbrs = [], []
        for slug, (bprobe, ood_hs, ood1_r, _) in base_probes_for_adapt.items():
            X_o1 = _extract_feature_matrix(ood_hs, ood1_r, "multi_L2_L")
            ev = _eval_fewshot_global_ood(ood1_r, X_o1, bprobe, n_entities_cal=10, alpha=0.05, lam_anc=lam, n_reps=15, seed=42)
            xf = ev["xfit_adapted_shrinkage"]
            covs.append(xf["cov_mean"])
            cbrs.append(xf["worst_cbr_mean"])
        mean_cov = float(np.mean(covs))
        mean_cbr = float(np.mean(cbrs))
        lam_scores[str(lam)] = {"ood1_mean_cov_a005": round(mean_cov, 4), "ood1_mean_worst_cbr_a005": round(mean_cbr, 4)}
        # Select highest coverage on OOD-1 subject to mean worst-CBR <= 0.085
        score_l = mean_cov if mean_cbr <= 0.085 else mean_cov - 5.0 * (mean_cbr - 0.085)
        if score_l > best_cov_ood1:
            best_cov_ood1 = score_l
            best_lam = float(lam)

    ood2_adapt_out["lam_anc_selection_ood1"] = {"selected_lam_anc": best_lam, "grid": lam_scores}

    # --- Evaluate global entity-disjoint adaptation on OOD-1 & Clean OOD-2 (50 draws) ---
    for slug, label, _ in V5_MODELS:
        if slug not in base_probes_for_adapt:
            continue
        bprobe, ood_hs, ood1_r, ood2_r = base_probes_for_adapt[slug]
        m_out: Dict[str, Any] = {"label": label}
        for dname, drecs in (("ood1", ood1_r), ("ood2_clean", ood2_r)):
            X_d = _extract_feature_matrix(ood_hs, drecs, "multi_L2_L")
            m_out[dname] = {}
            for alpha in (0.05, 0.10):
                ak = f"alpha_{alpha:.2f}".replace(".", "")
                m_out[dname][ak] = {}
                for k_ent in (5, 10):
                    m_out[dname][ak][f"k_ent_{k_ent}"] = _eval_fewshot_global_ood(
                        drecs, X_d, bprobe, n_entities_cal=k_ent, alpha=alpha, lam_anc=best_lam, n_reps=50, seed=42
                    )
        ood2_adapt_out["models"][slug] = m_out

    _atomic_write_json(out_dir / "v5_multidepth_probe.json", multidepth_out)
    _atomic_write_json(out_dir / "v5_ood2_adaptation.json", ood2_adapt_out)
    print(f"V5 CPU breakthrough analysis complete -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="outputs/v5")
    args = parser.parse_args()
    run_v5_analysis(Path(args.out_dir))
