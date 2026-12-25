"""Statistical evaluation, bootstrap CI, & leakage-free L2 logistic probes (CPU float64)."""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from evals.metrics import exact_mcnemar_p


def auroc_fp64(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney AUROC on CPU float64."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def bootstrap_ci_mean(values: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, float]:
    """Compute 95% percentile bootstrap CI on CPU float64."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down correction."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _sigmoid_fp64(z: np.ndarray) -> np.ndarray:
    """Overflow-safe elementwise logistic sigmoid in float64."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_ridge_logistic_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    c_reg: float = 1.0,
    sample_weight: Optional[np.ndarray] = None,
    max_iter: int = 250,
) -> Dict[str, Any]:
    """Fit L2-regularized logistic regression on CPU float64 using train-only standardization."""
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X_train must be a non-empty 2D array, got shape {X.shape}.")
    y_arr = np.asarray(y_train)
    if y_arr.ndim != 1 or y_arr.shape[0] != X.shape[0]:
        raise ValueError(
            f"Expected 1D y_train of length {X.shape[0]}, got shape {y_arr.shape}."
        )
    y = np.asarray(y_arr, dtype=np.int64)

    if sample_weight is not None:
        sw = np.asarray(sample_weight, dtype=np.float64)
        if sw.ndim != 1 or sw.shape[0] != len(y):
            raise ValueError(
                f"Expected 1D sample_weight of length {len(y)}, got shape {sw.shape}."
            )
        if not np.all(np.isfinite(sw)) or np.any(sw < 0.0):
            raise ValueError("sample_weight must be finite and non-negative.")
    else:
        sw = np.ones(len(y), dtype=np.float64)

    mean = np.mean(X, axis=0)
    std = np.maximum(1e-6, np.std(X, axis=0))
    Xs = (X - mean) / std
    uniq = np.unique(y)
    if len(uniq) < 2:
        sw_sum = float(np.sum(sw))
        prob = float(np.sum(sw * y) / sw_sum) if sw_sum > 0.0 else float(np.mean(y))
        return {"trivial": True, "prob": prob, "mean": mean, "std": std}

    y_pm = np.where(y == 1, 1.0, -1.0)
    d = Xs.shape[1]
    inv_c = 1.0 / max(1e-9, float(c_reg))

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = Xs @ w + b
        yz = y_pm * z
        loss = float(np.sum(sw * np.logaddexp(0.0, -yz)) + 0.5 * inv_c * np.dot(w, w))
        # sig(-yz) = 1 / (1 + exp(yz))
        sig_neg = _sigmoid_fp64(-yz)
        coeff = -sw * y_pm * sig_neg
        grad_w = Xs.T @ coeff + inv_c * w
        grad_b = float(np.sum(coeff))
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = grad_w
        grad[d] = grad_b
        return loss, grad

    x0 = np.zeros(d + 1, dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        x0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": 1e-9},
    )
    return {
        "trivial": False,
        "w": res.x[:d].copy(),
        "b": float(res.x[d]),
        "mean": mean,
        "std": std,
    }


def predict_ridge_logits(probe: Dict[str, Any], X_test: np.ndarray) -> np.ndarray:
    """Linear pre-sigmoid log-odds z = ((X - mu) / sigma) @ w + b."""
    if not isinstance(probe, dict) and isinstance(X_test, dict):
        probe, X_test = X_test, probe
    X = np.asarray(X_test, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X_test must be a 2D array, got shape {X.shape}.")
    if probe.get("trivial"):
        p = float(np.clip(float(probe["prob"]), 1e-6, 1.0 - 1e-6))
        return np.full(len(X), float(np.log(p / (1.0 - p))), dtype=np.float64)
    Xs = (X - probe["mean"]) / probe["std"]
    return Xs @ probe["w"] + float(probe["b"])


def predict_ridge_logistic_probe(probe: Dict[str, Any], X_test: np.ndarray) -> np.ndarray:
    """Predict conflict probabilities using train-fitted scaler & weights (zero test leakage)."""
    X = np.asarray(X_test, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X_test must be a 2D array, got shape {X.shape}.")
    if probe.get("trivial"):
        return np.full(len(X), float(probe["prob"]), dtype=np.float64)
    return _sigmoid_fp64(predict_ridge_logits(probe, X))


def evaluate_linear_probes_b4(
    records: List[dict],
    hidden_npz: Dict[str, np.ndarray],
    languages: List[str],
    n_folds: int = 5,
    c_reg: float = 1.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Evaluate B4 layerwise linear probes (L_over_2 vs L) with entity-disjoint CV & eng->non-eng transfer."""
    core_recs = [
        r for r in records
        if r.get("part_tag", "core") == "core" and r["sample_id"] in hidden_npz
    ]
    if not core_recs:
        return {"status": "skipped_no_core_hidden_states"}

    out: Dict[str, object] = {"n_core_with_hidden": len(core_recs), "layers": {}}
    rng = np.random.default_rng(seed)

    for layer_idx, layer_name in ((0, "L_over_2"), (1, "L")):
        within_lang: Dict[str, dict] = {}
        for lang in languages:
            l_recs = [r for r in core_recs if r["Lq"] == lang]
            ents = sorted({r["entity_id"] for r in l_recs})
            if len(ents) < 2 or len({r["c"] for r in l_recs}) < 2:
                continue
            k_folds = min(n_folds, len(ents))
            shuffled = list(rng.permutation(ents))
            folds = [set(shuffled[i::k_folds]) for i in range(k_folds)]
            oof_y: List[int] = []
            oof_p: List[float] = []
            for f_idx in range(k_folds):
                val_ents = folds[f_idx]
                tr_recs = [r for r in l_recs if r["entity_id"] not in val_ents]
                va_recs = [r for r in l_recs if r["entity_id"] in val_ents]
                if not tr_recs or not va_recs or len({r["c"] for r in tr_recs}) < 2:
                    continue
                X_tr = np.stack([hidden_npz[r["sample_id"]][layer_idx] for r in tr_recs], axis=0)
                y_tr = np.array([r["c"] for r in tr_recs], dtype=np.int64)
                X_va = np.stack([hidden_npz[r["sample_id"]][layer_idx] for r in va_recs], axis=0)
                probe = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=c_reg)
                preds = predict_ridge_logistic_probe(probe, X_va)
                oof_y.extend(int(r["c"]) for r in va_recs)
                oof_p.extend(float(p) for p in preds)
            if oof_y and len(set(oof_y)) == 2:
                auroc = auroc_fp64(np.array(oof_y, dtype=np.int64), np.array(oof_p, dtype=np.float64))
                within_lang[lang] = {"n": len(oof_y), "n_entities": len(ents), "auroc": round(auroc, 4)}

        cross_lingual: Dict[str, dict] = {}
        eng_recs = [r for r in core_recs if r["Lq"] == "eng_Latn"]
        if eng_recs and len({r["c"] for r in eng_recs}) == 2:
            X_eng = np.stack([hidden_npz[r["sample_id"]][layer_idx] for r in eng_recs], axis=0)
            y_eng = np.array([r["c"] for r in eng_recs], dtype=np.int64)
            eng_probe = fit_ridge_logistic_probe(X_eng, y_eng, c_reg=c_reg)
            for lang in languages:
                if lang == "eng_Latn":
                    continue
                t_recs = [r for r in core_recs if r["Lq"] == lang]
                if not t_recs or len({r["c"] for r in t_recs}) < 2:
                    continue
                X_t = np.stack([hidden_npz[r["sample_id"]][layer_idx] for r in t_recs], axis=0)
                y_t = np.array([r["c"] for r in t_recs], dtype=np.int64)
                preds_t = predict_ridge_logistic_probe(eng_probe, X_t)
                auroc_t = auroc_fp64(y_t, preds_t)
                cross_lingual[lang] = {"n": len(t_recs), "auroc": round(auroc_t, 4)}

        within_mean = float(np.mean([v["auroc"] for v in within_lang.values()])) if within_lang else None
        cross_mean = float(np.mean([v["auroc"] for v in cross_lingual.values()])) if cross_lingual else None
        out["layers"][layer_name] = {
            "within_language_cv": within_lang,
            "within_language_mean_auroc": round(within_mean, 4) if within_mean is not None else None,
            "zero_shot_eng_to_non_eng": cross_lingual,
            "zero_shot_mean_auroc": round(cross_mean, 4) if cross_mean is not None else None,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.input or not Path(args.input).exists():
        print("No evaluation input JSONL provided yet; run inference first.")
        return
    print(f"Loaded {args.input} for split={args.split}, seed={args.seed}")


if __name__ == "__main__":
    main()
