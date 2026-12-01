"""Frozen evaluation metrics (CPU float64) for PCCP & MS-CCA (OUT_OF_SCOPE after Phase 3)."""
import math
import numpy as np
from scipy.stats import binomtest


def shannon_entropy_fp64(topk_logits: np.ndarray) -> float:
    """Compute Shannon entropy in nats on CPU float64 from top-k logits."""
    logits = np.asarray(topk_logits, dtype=np.float64)
    shifted = logits - np.max(logits)
    probs = np.exp(shifted)
    probs /= np.sum(probs)
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log(probs)))


def compute_directional_bias(flips_a_to_b: int, flips_b_to_a: int, n_pairs: int) -> float:
    """Compute directional language bias B in [-1, 1]."""
    if n_pairs <= 0:
        return 0.0
    return float((flips_a_to_b - flips_b_to_a) / n_pairs)


def compute_pef(abs_b_word: float, abs_b_token: float, min_denom: float = 0.05) -> float | None:
    """Compute Parity-Explained Fraction only when |B_W| >= min_denom."""
    if abs_b_word < min_denom:
        return None
    return float((abs_b_word - abs_b_token) / abs_b_word)


def mondrian_conformal_threshold(scores_conflict: np.ndarray, alpha: float = 0.10) -> float:
    """Compute finite-sample Split Conformal threshold for non-conformity r = -S."""
    r_nonconf = -np.asarray(scores_conflict, dtype=np.float64)
    n1 = len(r_nonconf)
    if n1 == 0:
        raise ValueError("Calibration conflict set for language cannot be empty.")
    q_num = math.ceil((n1 + 1) * (1.0 - alpha))
    if q_num > n1:
        return float("inf")
    q_level = q_num / n1
    return float(np.quantile(r_nonconf, q_level, method="higher"))


def exact_mcnemar_p(b_only: int, c_only: int) -> float:
    """Exact two-sided McNemar test via binomial test."""
    n = b_only + c_only
    if n == 0:
        return 1.0
    return float(binomtest(b_only, n=n, p=0.5, alternative="two-sided").pvalue)
