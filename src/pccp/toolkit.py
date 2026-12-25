"""Lightweight open-source toolkit for Multi-Depth Contrastive Probing & Conformal Abstention."""
from __future__ import annotations

from typing import Any

import numpy as np

from .conformal import (
    minimum_mondrian_sample_size,
    shrinkage_mondrian_threshold,
)
from .stats import fit_ridge_logistic_probe, predict_ridge_logits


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
        self.probe_: dict[str, Any] | None = None

    def _validate_features(
        self, h_mid: np.ndarray, h_last: np.ndarray, check_widths: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        xm = np.asarray(h_mid, dtype=np.float64)
        xl = np.asarray(h_last, dtype=np.float64)
        if xm.ndim != 2 or xl.ndim != 2:
            raise ValueError(
                f"Expected 2D arrays for h_mid and h_last, got shapes {xm.shape} and {xl.shape}."
            )
        if xm.shape[0] == 0 or xm.shape[1] == 0 or xl.shape[1] == 0:
            raise ValueError(
                f"h_mid and h_last must be non-empty, got shapes {xm.shape} and {xl.shape}."
            )
        if xm.shape[0] != xl.shape[0]:
            raise ValueError(
                f"Row count mismatch between h_mid ({xm.shape[0]}) and h_last ({xl.shape[0]})."
            )
        if check_widths:
            assert self.mean_mid_ is not None and self.mean_last_ is not None
            if xm.shape[1] != self.mean_mid_.shape[0] or xl.shape[1] != self.mean_last_.shape[0]:
                raise ValueError(
                    f"Feature width mismatch: expected ({self.mean_mid_.shape[0]}, {self.mean_last_.shape[0]}), "
                    f"got ({xm.shape[1]}, {xl.shape[1]})."
                )
        return xm, xl

    def fit(
        self,
        h_mid: np.ndarray,
        h_last: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "MultiDepthContrastiveProbe":
        """Fit standardized [h_mid; h_last] probe on binary conflict labels (0/1)."""
        xm, xl = self._validate_features(h_mid, h_last, check_widths=False)
        yv = np.asarray(y)
        if yv.ndim != 1 or yv.shape[0] != xm.shape[0]:
            raise ValueError(
                f"Expected 1D y of length {xm.shape[0]}, got shape {yv.shape}."
            )
        X = np.concatenate([xm, xl], axis=1)
        probe = fit_ridge_logistic_probe(
            X,
            yv,
            c_reg=self.C,
            sample_weight=sample_weight,
            max_iter=self.max_iter,
        )
        self.probe_ = probe
        d_mid = xm.shape[1]
        self.mean_mid_ = probe["mean"][:d_mid]
        self.std_mid_ = probe["std"][:d_mid]
        self.mean_last_ = probe["mean"][d_mid:]
        self.std_last_ = probe["std"][d_mid:]
        if probe.get("trivial"):
            p = float(np.clip(float(probe["prob"]), 1e-6, 1.0 - 1e-6))
            self.coef_ = np.zeros(X.shape[1], dtype=np.float64)
            self.intercept_ = float(np.log(p / (1.0 - p)))
        else:
            self.coef_ = probe["w"]
            self.intercept_ = float(probe["b"])
        return self

    def decision_function(self, h_mid: np.ndarray, h_last: np.ndarray) -> np.ndarray:
        """Return unbounded logit scores z = w^T x + b."""
        if self.coef_ is None or self.probe_ is None:
            raise RuntimeError("MultiDepthContrastiveProbe must be fitted before scoring.")
        xm, xl = self._validate_features(h_mid, h_last, check_widths=True)
        X = np.concatenate([xm, xl], axis=1)
        return predict_ridge_logits(self.probe_, X)

    def predict_proba(self, h_mid: np.ndarray, h_last: np.ndarray) -> np.ndarray:
        """Return overflow-safe conflict probabilities P(y=1 | h_mid, h_last)."""
        z = self.decision_function(h_mid, h_last)
        out = np.empty_like(z, dtype=np.float64)
        pos = z >= 0.0
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        out[~pos] = ez / (1.0 + ez)
        return out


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
