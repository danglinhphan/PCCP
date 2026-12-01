"""Mondrian Split Conformal Conflict Abstention (MS-CCA), Hierarchical Shrinkage MS-CCA, & Global CRC baseline."""
import math
from typing import Dict, List, Optional
import numpy as np
from scipy.stats import beta as beta_dist
from evals.metrics import mondrian_conformal_threshold


def fit_per_language_baseline_stats(
    records: List[dict], languages: List[str]
) -> Dict[str, Dict[str, float]]:
    """Fit mean and std of raw uncertainty on non-conflict (c=0) calibration split."""
    stats: Dict[str, Dict[str, float]] = {}
    for lang in languages:
        subset = [r for r in records if r["c"] == 0 and r["Lq"] == lang]
        if not subset:
            stats[lang] = {"mean_margin": 0.0, "std_margin": 1.0, "mean_entropy": 0.0, "std_entropy": 1.0}
            continue
        margins = np.array([r["margin"] for r in subset], dtype=np.float64)
        entropies = np.array([r["entropy"] for r in subset], dtype=np.float64)
        stats[lang] = {
            "mean_margin": float(np.mean(margins)),
            "std_margin": float(max(1e-6, np.std(margins, ddof=1) if len(margins) > 1 else 1.0)),
            "mean_entropy": float(np.mean(entropies)),
            "std_entropy": float(max(1e-6, np.std(entropies, ddof=1) if len(entropies) > 1 else 1.0)),
        }
    return stats


def fit_shrinkage_baseline_stats(
    records: List[dict], languages: List[str], tau0: float = 10.0
) -> Dict[str, Dict[str, float]]:
    """Fit Empirical-Bayes shrinkage mean and std on c=0 calibration records (CPU float64).

    Shrinks per-language baseline moments toward the pooled c=0 calibration distribution
    with prior pseudo-count tau0 >= 0, preventing degenerate standardization when n_{L,0} is small.
    """
    if tau0 < 0.0:
        raise ValueError(f"tau0 must be non-negative, got {tau0}")
    c0_all = [r for r in records if r["c"] == 0]
    if not c0_all:
        return {
            lang: {"mean_margin": 0.0, "std_margin": 1.0, "mean_entropy": 0.0, "std_entropy": 1.0}
            for lang in languages
        }

    pool_m = np.array([r["margin"] for r in c0_all], dtype=np.float64)
    pool_e = np.array([r["entropy"] for r in c0_all], dtype=np.float64)
    pool_mean_m = float(np.mean(pool_m))
    pool_var_m = float(np.var(pool_m, ddof=1)) if len(pool_m) > 1 else 1.0
    pool_mean_e = float(np.mean(pool_e))
    pool_var_e = float(np.var(pool_e, ddof=1)) if len(pool_e) > 1 else 1.0

    stats: Dict[str, Dict[str, float]] = {}
    for lang in languages:
        subset = [r for r in c0_all if r["Lq"] == lang]
        n0 = len(subset)
        if n0 == 0:
            stats[lang] = {
                "mean_margin": pool_mean_m,
                "std_margin": float(max(1e-6, math.sqrt(pool_var_m))),
                "mean_entropy": pool_mean_e,
                "std_entropy": float(max(1e-6, math.sqrt(pool_var_e))),
            }
            continue

        margins = np.array([r["margin"] for r in subset], dtype=np.float64)
        entropies = np.array([r["entropy"] for r in subset], dtype=np.float64)
        w_mean = n0 / (n0 + tau0) if (n0 + tau0) > 0.0 else 1.0
        dof_l = max(0, n0 - 1)
        w_var = dof_l / (dof_l + tau0) if (dof_l + tau0) > 0.0 else 1.0

        var_m_l = float(np.var(margins, ddof=1)) if n0 > 1 else pool_var_m
        var_e_l = float(np.var(entropies, ddof=1)) if n0 > 1 else pool_var_e

        stats[lang] = {
            "mean_margin": float(w_mean * np.mean(margins) + (1.0 - w_mean) * pool_mean_m),
            "std_margin": float(max(1e-6, math.sqrt(w_var * var_m_l + (1.0 - w_var) * pool_var_m))),
            "mean_entropy": float(w_mean * np.mean(entropies) + (1.0 - w_mean) * pool_mean_e),
            "std_entropy": float(max(1e-6, math.sqrt(w_var * var_e_l + (1.0 - w_var) * pool_var_e))),
        }
    return stats


def compute_uncertainty_score(rec: dict, lang_stat: Dict[str, float], beta: float = 0.5) -> float:
    """Compute standardized conflict uncertainty score S(x) = -z(margin) + beta * z(entropy)."""
    z_margin = (rec["margin"] - lang_stat["mean_margin"]) / lang_stat["std_margin"]
    z_entropy = (rec["entropy"] - lang_stat["mean_entropy"]) / lang_stat["std_entropy"]
    return float(-z_margin + beta * z_entropy)


def compute_c0_similarity_weights(
    c0_scores_by_lang: Dict[str, np.ndarray],
    target_lang: str,
    gamma: float = 1.0,
) -> Dict[str, float]:
    """Compute similarity weights exp(-gamma * W_1(F_{L,0}, F_{L',0})) on c=0 non-conflict scores.

    Completely independent of c=1 conflict labels, preserving conformal validity.
    """
    from scipy.stats import wasserstein_distance

    target_scores = np.asarray(c0_scores_by_lang[target_lang], dtype=np.float64)
    weights: Dict[str, float] = {}
    for lang, scores in c0_scores_by_lang.items():
        if lang == target_lang:
            continue
        arr = np.asarray(scores, dtype=np.float64)
        if len(target_scores) == 0 or len(arr) == 0:
            weights[lang] = 1.0
        else:
            dist = float(wasserstein_distance(target_scores, arr))
            weights[lang] = float(math.exp(-gamma * dist))
    return weights


def shrinkage_mondrian_threshold(
    scores_in_lang: np.ndarray,
    scores_other_langs: np.ndarray,
    alpha: float = 0.10,
    kappa: Optional[float] = None,
    other_weights: Optional[np.ndarray] = None,
    smoothed: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Compute Non-Exchangeable Hierarchical Shrinkage Mondrian threshold for r = -S.

    In-language conflict calibration points receive weight w_in = 1.0, the test point
    receives w_test = 1.0, and out-of-language calibration points receive adaptive weight
    rho_L = min(1.0, W_{-L} / n_out) with W_{-L} = kappa^2 / (n_in + kappa), optionally
    modulated by normalized similarity weights `other_weights` (e.g., from c=0 Wasserstein).
    When `smoothed=True`, applies Vovk's boundary randomization to prevent small-n
    discretization cliffs (such as n_in=10, kappa=20, alpha=0.05).
    Setting kappa = 0.0 recovers unpooled Mondrian Split Conformal.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    s_in = np.asarray(scores_in_lang, dtype=np.float64)
    s_out = np.asarray(scores_other_langs, dtype=np.float64)
    n_in = len(s_in)
    n_out = len(s_out)
    if n_in + n_out == 0:
        raise ValueError("Combined calibration conflict set cannot be empty.")

    kappa_val = float(math.ceil((1.0 - alpha) / alpha) + 1) if kappa is None else float(kappa)
    if kappa_val < 0.0:
        raise ValueError(f"kappa must be non-negative, got {kappa_val}")
    if kappa_val == 0.0 or n_out == 0:
        return exact_mondrian_conformal_threshold(s_in, alpha=alpha)

    w_other_total = (kappa_val * kappa_val) / (n_in + kappa_val)
    if other_weights is not None:
        ow = np.asarray(other_weights, dtype=np.float64)
        if len(ow) != n_out:
            raise ValueError(f"other_weights length {len(ow)} != n_out {n_out}")
        ow = np.maximum(0.0, ow)
        pos_mask = ow > 0.0
        n_pos = int(np.sum(pos_mask))
        if n_pos == 0:
            w_out = np.full(n_out, min(1.0, w_other_total / n_out), dtype=np.float64)
        else:
            ow_sum = float(np.sum(ow))
            target_sum = min(float(n_pos), w_other_total)
            w_cand = (ow / ow_sum) * target_sum
            if float(np.max(w_cand)) <= 1.0 + 1e-12:
                w_out = np.clip(w_cand, 0.0, 1.0)
            else:
                # Water-filling cap rho_{L, L'} = min(1.0, lambda_L * w_{L'}) per Assumption A3
                lo_lam = 0.0
                hi_lam = 1.0 / float(np.min(ow[pos_mask]))
                for _ in range(80):
                    mid = 0.5 * (lo_lam + hi_lam)
                    if float(np.sum(np.minimum(1.0, mid * ow))) < target_sum:
                        lo_lam = mid
                    else:
                        hi_lam = mid
                w_out = np.minimum(1.0, 0.5 * (lo_lam + hi_lam) * ow)
    else:
        rho = min(1.0, w_other_total / n_out)
        w_out = np.full(n_out, rho, dtype=np.float64)

    r_vals = -np.concatenate([s_in, s_out])
    weights = np.concatenate([np.ones(n_in, dtype=np.float64), w_out])
    norm_weights = weights / (float(np.sum(weights)) + 1.0)
    order = np.argsort(r_vals, kind="mergesort")
    sorted_w = norm_weights[order]
    cum_w = np.cumsum(sorted_w)
    target = 1.0 - alpha

    if smoothed:
        gen = rng if rng is not None else np.random.default_rng(42)
        idx = int(np.searchsorted(cum_w, target, side="left"))
        if idx >= len(r_vals):
            return float("inf")
        prev_cum = float(cum_w[idx - 1]) if idx > 0 else 0.0
        step_w = float(sorted_w[idx])
        if step_w > 0.0 and idx > 0:
            # Interpolate/randomize between idx-1 and idx to eliminate discretization cliff
            prob_upper = (target - prev_cum) / step_w
            if gen.random() > prob_upper:
                return float(r_vals[order[idx - 1]])
        return float(r_vals[order[idx]])

    idx = int(np.searchsorted(cum_w, target, side="left"))
    if idx >= len(r_vals):
        return float("inf")
    return float(r_vals[order[idx]])


def calibrate_shrinkage_mondrian_thresholds(
    cal_records: List[dict],
    stats_by_lang: Dict[str, Dict[str, float]],
    languages: List[str],
    beta: float = 0.5,
    alpha: float = 0.10,
    kappa: Optional[float] = None,
) -> Dict[str, float]:
    """Calibrate per-language Hierarchical Shrinkage Mondrian thresholds on c=1 records."""
    c1_records = [r for r in cal_records if r["c"] == 1]
    if not c1_records:
        raise ValueError("Calibration conflict (c=1) set cannot be empty.")

    thresholds: Dict[str, float] = {}
    for lang in languages:
        s_in = np.array(
            [
                compute_uncertainty_score(r, stats_by_lang[lang], beta=beta)
                for r in c1_records
                if r["Lq"] == lang
            ],
            dtype=np.float64,
        )
        s_out = np.array(
            [
                compute_uncertainty_score(r, stats_by_lang[r["Lq"]], beta=beta)
                for r in c1_records
                if r["Lq"] != lang
            ],
            dtype=np.float64,
        )
        thresholds[lang] = shrinkage_mondrian_threshold(s_in, s_out, alpha=alpha, kappa=kappa)
    return thresholds


def calibrate_similarity_shrinkage_mondrian_thresholds(
    cal_records: List[dict],
    stats_by_lang: Dict[str, Dict[str, float]],
    languages: List[str],
    beta: float = 0.5,
    alpha: float = 0.10,
    kappa: Optional[float] = None,
    gamma: float = 1.0,
    d0_records: Optional[List[dict]] = None,
) -> Dict[str, float]:
    """Calibrate Generalized Theorem 1 W1 similarity-weighted Shrinkage MS-CCA thresholds.

    Computes exp(-gamma * W1(F_{L,0}, F_{L',0})) strictly on c=0 observations from
    `d0_records` (e.g., isolated val c=0 for Ablation A8) or cal c=0 rows, with zero
    c=1 label leakage and water-filling bounded weights in [0, 1] per Assumption A3.
    """
    c1_records = [r for r in cal_records if r["c"] == 1]
    if not c1_records:
        raise ValueError("Calibration conflict (c=1) set cannot be empty.")

    d0_pool = [r for r in (d0_records if d0_records is not None else cal_records) if r["c"] == 0]
    c0_scores_by_lang: Dict[str, np.ndarray] = {
        lang: np.array(
            [
                compute_uncertainty_score(r, stats_by_lang[lang], beta=beta)
                for r in d0_pool
                if r["Lq"] == lang
            ],
            dtype=np.float64,
        )
        for lang in languages
    }

    thresholds: Dict[str, float] = {}
    for lang in languages:
        s_in = np.array(
            [
                compute_uncertainty_score(r, stats_by_lang[lang], beta=beta)
                for r in c1_records
                if r["Lq"] == lang
            ],
            dtype=np.float64,
        )
        out_recs = [r for r in c1_records if r["Lq"] != lang]
        s_out = np.array(
            [
                compute_uncertainty_score(r, stats_by_lang[r["Lq"]], beta=beta)
                for r in out_recs
            ],
            dtype=np.float64,
        )
        if len(s_in) + len(s_out) == 0:
            thresholds[lang] = float("inf")
            continue
        if len(s_out) == 0:
            thresholds[lang] = shrinkage_mondrian_threshold(s_in, s_out, alpha=alpha, kappa=kappa)
            continue
        sim_weights = compute_c0_similarity_weights(c0_scores_by_lang, target_lang=lang, gamma=gamma)
        other_weights = np.array([sim_weights.get(r["Lq"], 1.0) for r in out_recs], dtype=np.float64)
        thresholds[lang] = shrinkage_mondrian_threshold(
            s_in, s_out, alpha=alpha, kappa=kappa, other_weights=other_weights
        )
    return thresholds


def minimum_mondrian_sample_size(
    alpha: float = 0.05,
    epsilon: float = 0.05,
    delta: float = 0.05,
    n_languages: int = 6,
    n_max: int = 10000,
) -> Dict[str, int]:
    """Return universal suffix minimum per-language c=1 counts for finite-sample Mondrian bounds.

    Conditional miscoverage satisfies R_L ~ Beta(k, n + 1 - k) with k = floor((n + 1) * alpha).
    Because P(R_L > alpha + epsilon) is non-monotonic in n across integer jumps of k, we return
    the smallest n_0 such that P(R_L > alpha + epsilon) <= target holds for ALL n in [n_0, n_max].
    """
    if not (0.0 < alpha < 1.0) or epsilon <= 0.0 or not (0.0 < delta < 1.0) or n_languages < 1:
        raise ValueError("Invalid parameters for minimum sample size calculation.")
    n_finite = math.ceil((1.0 - alpha) / alpha)
    last_bad_single = n_finite - 1
    last_bad_bonf = n_finite - 1
    for n in range(n_finite, n_max + 1):
        k = math.floor((n + 1) * alpha)
        if k <= 0:
            last_bad_single = n
            last_bad_bonf = n
            continue
        prob_exceed = float(beta_dist.sf(alpha + epsilon, k, n + 1 - k))
        if prob_exceed > delta:
            last_bad_single = n
        if prob_exceed > delta / n_languages:
            last_bad_bonf = n
    return {
        "min_n_finite": n_finite,
        "min_n_single_lang": last_bad_single + 1,
        "min_n_bonferroni": last_bad_bonf + 1,
    }


def exact_mondrian_conformal_threshold(scores_conflict: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample Split Conformal order statistic for r = -S (zero +1 rank bias)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    r_nonconf = np.sort(-np.asarray(scores_conflict, dtype=np.float64), kind="mergesort")
    n1 = len(r_nonconf)
    if n1 == 0:
        raise ValueError("Calibration conflict set cannot be empty.")
    q_num = math.ceil((n1 + 1) * (1.0 - alpha))
    if q_num > n1:
        return float("inf")
    return float(r_nonconf[q_num - 1])


def calibrate_exact_mondrian_thresholds(
    cal_records: List[dict],
    stats_by_lang: Dict[str, Dict[str, float]],
    languages: List[str],
    beta: float = 0.5,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Calibrate per-language Split Conformal thresholds using exact order statistics (no +1 rank bias)."""
    c1_all = [r for r in cal_records if r["c"] == 1]
    if not c1_all:
        raise ValueError("Calibration conflict (c=1) set cannot be empty.")
    thresholds: Dict[str, float] = {}
    for lang in languages:
        scores = np.array(
            [compute_uncertainty_score(r, stats_by_lang[lang], beta=beta) for r in c1_all if r["Lq"] == lang],
            dtype=np.float64,
        )
        thresholds[lang] = float("inf") if len(scores) == 0 else exact_mondrian_conformal_threshold(scores, alpha=alpha)
    return thresholds


def calibrate_exact_global_threshold(
    cal_records: List[dict],
    stats_by_lang: Dict[str, Dict[str, float]],
    beta: float = 0.5,
    alpha: float = 0.10,
) -> float:
    """Global Split CRC threshold using exact order statistics."""
    scores = np.array(
        [compute_uncertainty_score(r, stats_by_lang[r["Lq"]], beta=beta) for r in cal_records if r["c"] == 1],
        dtype=np.float64,
    )
    return exact_mondrian_conformal_threshold(scores, alpha=alpha)


def calibrate_clustered_mondrian_thresholds(
    cal_records: List[dict],
    stats_by_lang: Dict[str, Dict[str, float]],
    languages: List[str],
    beta: float = 0.5,
    alpha: float = 0.10,
    n_clusters: int = 2,
    cluster_fit_records: Optional[List[dict]] = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Clustered Conformal Prediction baseline (Ding et al., NeurIPS 2023).

    Clusters languages into M groups by non-conformity quantile embeddings [0.25, 0.5, 0.75, 0.9]
    computed strictly from an independent clustering split (cluster_fit_records, or 30% of cal_records
    when cluster_fit_records is omitted), routes scarce languages (n_{L,1} < ceil((1-alpha)/alpha))
    to a pooled null cluster, and calibrates exact conformal thresholds per cluster on cal_records.
    """
    c1_cal = [r for r in cal_records if r["c"] == 1]
    if not c1_cal:
        raise ValueError("Calibration conflict (c=1) set cannot be empty.")

    if cluster_fit_records is not None:
        fit_c1 = [r for r in cluster_fit_records if r["c"] == 1]
        calib_c1 = c1_cal
    else:
        rng = np.random.default_rng(seed)
        fit_c1, calib_c1 = [], []
        for lang in languages:
            lang_rows = [r for r in c1_cal if r["Lq"] == lang]
            if len(lang_rows) <= 2:
                calib_c1.extend(lang_rows)
            else:
                perm = rng.permutation(len(lang_rows))
                n_fit = max(1, int(round(0.30 * len(lang_rows))))
                fit_idx = set(perm[:n_fit].tolist())
                for idx, row in enumerate(lang_rows):
                    (fit_c1 if idx in fit_idx else calib_c1).append(row)

    n_min = math.ceil((1.0 - alpha) / alpha)
    q_grid = [0.25, 0.50, 0.75, 0.90]
    eligible: List[str] = []
    null_langs: List[str] = []
    embeddings: Dict[str, np.ndarray] = {}

    for lang in languages:
        cal_cnt = sum(1 for r in calib_c1 if r["Lq"] == lang)
        fit_scores = np.array(
            [-compute_uncertainty_score(r, stats_by_lang[lang], beta=beta) for r in fit_c1 if r["Lq"] == lang],
            dtype=np.float64,
        )
        if cal_cnt < n_min or len(fit_scores) == 0:
            null_langs.append(lang)
        else:
            eligible.append(lang)
            embeddings[lang] = np.quantile(fit_scores, q_grid)

    clusters: Dict[int, List[str]] = {}
    if len(eligible) <= 1 or n_clusters <= 1:
        clusters[0] = list(languages)
    else:
        m = min(n_clusters, len(eligible))
        mat = np.vstack([embeddings[l] for l in eligible])
        # Deterministic farthest-point initialization + 10 Lloyd steps on CPU float64
        centers = [mat[0].copy()]
        for _ in range(1, m):
            dists = np.min(np.stack([np.sum((mat - c) ** 2, axis=1) for c in centers], axis=1), axis=1)
            centers.append(mat[int(np.argmax(dists))].copy())
        centers_arr = np.vstack(centers)
        assign = np.zeros(len(eligible), dtype=np.int64)
        for _ in range(10):
            dists = np.stack([np.sum((mat - c) ** 2, axis=1) for c in centers_arr], axis=1)
            assign = np.argmin(dists, axis=1)
            for cid in range(m):
                members = mat[assign == cid]
                if len(members) > 0:
                    centers_arr[cid] = np.mean(members, axis=0)
        for idx, lang in enumerate(eligible):
            clusters.setdefault(int(assign[idx]), []).append(lang)
        if null_langs:
            # Null cluster pools scarce languages (or merges with all calib_c1 if null cluster < n_min)
            null_cnt = sum(1 for r in calib_c1 if r["Lq"] in null_langs)
            if null_cnt >= n_min:
                clusters[-1] = null_langs
            else:
                # Pool null languages over all calib_c1 per Ding et al. (2023) null-cluster fallback
                clusters[-1] = list(languages)

    thresholds: Dict[str, float] = {}
    for cid, lang_group in clusters.items():
        group_set = set(lang_group)
        grp_scores = np.array(
            [compute_uncertainty_score(r, stats_by_lang[r["Lq"]], beta=beta) for r in calib_c1 if r["Lq"] in group_set],
            dtype=np.float64,
        )
        thr = float("inf") if len(grp_scores) == 0 else exact_mondrian_conformal_threshold(grp_scores, alpha=alpha)
        target_langs = null_langs if cid == -1 and len(lang_group) == len(languages) and null_langs else lang_group
        for lang in target_langs:
            thresholds[lang] = thr
    return thresholds


def calibrate_mondrian_thresholds(
    cal_records: List[dict],
    stats_by_lang: Dict[str, Dict[str, float]],
    languages: List[str],
    beta: float = 0.5,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Calibrate per-language Split Conformal thresholds on c=1 calibration records."""
    thresholds: Dict[str, float] = {}
    for lang in languages:
        scores = np.array(
            [
                compute_uncertainty_score(r, stats_by_lang[lang], beta=beta)
                for r in cal_records
                if r["c"] == 1 and r["Lq"] == lang
            ],
            dtype=np.float64,
        )
        if len(scores) == 0:
            scores = np.array(
                [compute_uncertainty_score(r, stats_by_lang[r["Lq"]], beta=beta) for r in cal_records if r["c"] == 1],
                dtype=np.float64,
            )
        thresholds[lang] = mondrian_conformal_threshold(scores, alpha=alpha)
    return thresholds


def calibrate_global_threshold(
    cal_records: List[dict],
    stats_by_lang: Dict[str, Dict[str, float]],
    beta: float = 0.5,
    alpha: float = 0.10,
) -> float:
    """Global Split CRC baseline across all languages pooled."""
    scores = np.array(
        [
            compute_uncertainty_score(r, stats_by_lang[r["Lq"]], beta=beta)
            for r in cal_records
            if r["c"] == 1
        ],
        dtype=np.float64,
    )
    return mondrian_conformal_threshold(scores, alpha=alpha)


def predict_abstention(score: float, threshold: float) -> int:
    """Abstain / flag conflict (1) if non-conformity -S <= threshold (i.e. S >= -threshold)."""
    return int(-score <= threshold)
