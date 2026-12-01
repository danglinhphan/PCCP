"""Lightweight open-source toolkit for Multi-Depth Contrastive Probing & Conformal Abstention."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.pccp.conformal import (
    minimum_mondrian_sample_size,
    shrinkage_mondrian_threshold,
)


class MultiDepthContrastiveProbe:
    """Joint [L/2, L] standardized logit-space L2 logistic probe (pure NumPy/SciPy)."""

    def __init__(self, C: float = 1.0, max_iter: int = 500) -> None:
        self.C = C
        self.max_iter = max_iter
        self.mean_mid_: np.ndarray | None = None
        self.std_mid_: np.ndarray | None = None
        self.mean_last_: np.ndarray | None = None
        self.std_last_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _standardize(self, h_mid: np.ndarray, h_last: np.ndarray, fit: bool = False) -> np.ndarray:
        xm = np.asarray(h_mid, dtype=np.float64)
        xl = np.asarray(h_last, dtype=np.float64)
        if fit:
            self.mean_mid_ = xm.mean(axis=0)
            self.std_mid_ = np.maximum(xm.std(axis=0), 1e-6)
            self.mean_last_ = xl.mean(axis=0)
            self.std_last_ = np.maximum(xl.std(axis=0), 1e-6)
        xm = (xm - self.mean_mid_) / self.std_mid_
        xl = (xl - self.mean_last_) / self.std_last_
        return np.concatenate([xm, xl], axis=1)

    def fit(
        self,
        h_mid: np.ndarray,
        h_last: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "MultiDepthContrastiveProbe":
        """Fit standardized [h_mid; h_last] probe on binary conflict labels (0/1)."""
        X = self._standardize(h_mid, h_last, fit=True)
        yv = np.asarray(y, dtype=np.float64)
        sw = np.ones(len(yv), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        d = X.shape[1]
        reg = 1.0 / (2.0 * self.C)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[:d], params[d]
            z = X @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            nll = -np.sum(sw * (yv * np.log(p + 1e-12) + (1.0 - yv) * np.log(1.0 - p + 1e-12)))
            loss = nll + reg * np.dot(w, w)
            err = sw * (p - yv)
            gw = X.T @ err + 2.0 * reg * w
            gb = np.sum(err)
            return float(loss), np.concatenate([gw, [gb]])

        res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_ = res.x[:d]
        self.intercept_ = float(res.x[d])
        return self

    def decision_function(self, h_mid: np.ndarray, h_last: np.ndarray) -> np.ndarray:
        """Return unbounded logit scores z = w^T x + b."""
        if self.coef_ is None:
            raise RuntimeError("MultiDepthContrastiveProbe must be fitted before scoring.")
        X = self._standardize(h_mid, h_last, fit=False)
        return X @ self.coef_ + self.intercept_


class AdaptiveShrinkageConformal:
    """Language-conditional Uniform Adaptive Shrinkage MS-CCA (gamma=0) abstention."""

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha
        n_bounds = minimum_mondrian_sample_size(alpha=alpha)
        self.min_n_stable: int = int(n_bounds["min_n_single_lang"])
        self.thresholds: dict[str, float] = {}

    def fit(self, scores_by_lang: dict[str, np.ndarray]) -> "AdaptiveShrinkageConformal":
        """Calibrate per-language abstention thresholds tau_L on c=1 conflict scores."""
        self.thresholds = {}
        for lang, target_scores in scores_by_lang.items():
            other = [v for k, v in scores_by_lang.items() if k != lang]
            donor_scores = np.concatenate(other) if other else np.empty(0, dtype=np.float64)
            tau = shrinkage_mondrian_threshold(
                scores_in_lang=np.asarray(target_scores, dtype=np.float64),
                scores_other_langs=donor_scores,
                alpha=self.alpha,
            )
            self.thresholds[lang] = float(tau)
        return self

    def should_abstain(self, score: float, lang: str) -> bool:
        """Return True if nonconformity -score <= tau_L (i.e. score >= -tau_L)."""
        if lang not in self.thresholds:
            raise KeyError(f"Language '{lang}' not calibrated.")
        return -float(score) <= self.thresholds[lang]
