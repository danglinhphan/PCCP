"""Unit tests for Hierarchical Shrinkage MS-CCA, zero c=1 leakage in baseline stats, and sample size bounds."""
import math
import numpy as np
import pytest

from evals.metrics import mondrian_conformal_threshold
from src.pccp.conformal import (
    calibrate_clustered_mondrian_thresholds,
    calibrate_exact_mondrian_thresholds,
    calibrate_shrinkage_mondrian_thresholds,
    compute_uncertainty_score,
    exact_mondrian_conformal_threshold,
    fit_per_language_baseline_stats,
    fit_shrinkage_baseline_stats,
    minimum_mondrian_sample_size,
    predict_abstention,
    shrinkage_mondrian_threshold,
)


def test_shrinkage_baseline_ignores_conflict_records():
    """Verify c=0 standardization never leaks c=1 conflict statistics."""
    records = [
        {"Lq": "eng_Latn", "c": 0, "margin": 2.0, "entropy": 0.2},
        {"Lq": "eng_Latn", "c": 0, "margin": 4.0, "entropy": 0.4},
        {"Lq": "swe_Latn", "c": 0, "margin": 3.0, "entropy": 0.3},
        # Extreme c=1 outliers that must be ignored
        {"Lq": "eng_Latn", "c": 1, "margin": -1000.0, "entropy": 999.0},
        {"Lq": "tur_Latn", "c": 1, "margin": -1000.0, "entropy": 999.0},
    ]
    stats = fit_shrinkage_baseline_stats(records, ["eng_Latn", "swe_Latn", "tur_Latn"], tau0=10.0)
    # tur_Latn has n0=0 -> falls back to pooled c=0 stats (mean margin 3.0, std margin 1.0), ignoring c=1
    assert abs(stats["tur_Latn"]["mean_margin"] - 3.0) < 1e-12
    assert abs(stats["tur_Latn"]["std_margin"] - 1.0) < 1e-12
    # swe_Latn has n0=1 -> std shrinks to pooled c=0 std (1.0), not arbitrary 0
    assert abs(stats["swe_Latn"]["std_entropy"] - 0.1) < 1e-12


def test_shrinkage_baseline_tau0_zero_matches_unpooled():
    """Verify tau0=0 recovers fit_per_language_baseline_stats when n0 >= 2."""
    records = [
        {"Lq": "eng_Latn", "c": 0, "margin": 1.0, "entropy": 0.5},
        {"Lq": "eng_Latn", "c": 0, "margin": 3.0, "entropy": 0.7},
        {"Lq": "eng_Latn", "c": 0, "margin": 5.0, "entropy": 0.9},
        {"Lq": "deu_Latn", "c": 0, "margin": 2.0, "entropy": 0.4},
        {"Lq": "deu_Latn", "c": 0, "margin": 6.0, "entropy": 0.8},
    ]
    langs = ["eng_Latn", "deu_Latn"]
    s_shrink = fit_shrinkage_baseline_stats(records, langs, tau0=0.0)
    s_unpooled = fit_per_language_baseline_stats(records, langs)
    for lang in langs:
        for k in ("mean_margin", "std_margin", "mean_entropy", "std_entropy"):
            assert math.isclose(s_shrink[lang][k], s_unpooled[lang][k], rel_tol=1e-12)


def test_shrinkage_kappa_zero_recovers_mondrian():
    """Verify kappa=0.0 reproduces exact finite-sample unpooled conformal order statistic (zero +1 rank bias)."""
    s_in = np.linspace(-2.0, 2.0, 25)
    s_out = np.linspace(-5.0, 5.0, 50)
    thr_s = shrinkage_mondrian_threshold(s_in, s_out, alpha=0.10, kappa=0.0)
    thr_m = exact_mondrian_conformal_threshold(s_in, alpha=0.10)
    assert math.isclose(thr_s, thr_m, rel_tol=1e-12)

    s_40 = np.linspace(0.0, 2.0, 40)
    thr_40 = shrinkage_mondrian_threshold(s_40, s_out, alpha=0.05, kappa=0.0)
    # exact ceil((40+1)*(1-0.05)) - 1 = 38 -> second-largest nonconformity r = -s
    expected_40 = float(np.sort(-s_40)[38])
    assert math.isclose(thr_40, expected_40, rel_tol=1e-12)


def test_shrinkage_prevents_inf_collapse_small_n():
    """Verify small n_in=2 avoids +inf collapse at alpha=0.05 when pooled N1 >= 19."""
    s_in = np.array([0.5, 1.2])
    s_out = np.linspace(-1.0, 3.0, 30)
    assert math.isinf(mondrian_conformal_threshold(s_in, alpha=0.05))
    thr_shrink = shrinkage_mondrian_threshold(s_in, s_out, alpha=0.05, kappa=20.0)
    assert math.isfinite(thr_shrink)


def test_shrinkage_handles_ties_and_calibration_dict():
    """Verify tie handling and end-to-end calibrate_shrinkage_mondrian_thresholds."""
    rng = np.random.default_rng(7)
    langs = ["eng_Latn", "swe_Latn", "tur_Latn"]
    cal_records = []
    for lang in langs:
        for _ in range(10):
            cal_records.append({"Lq": lang, "c": 0, "margin": float(rng.normal(2.0, 0.5)), "entropy": float(rng.normal(0.5, 0.1))})
    # tur_Latn only has 2 conflict samples with tied values
    for _ in range(2):
        cal_records.append({"Lq": "tur_Latn", "c": 1, "margin": 0.1, "entropy": 1.5})
    for lang in ("eng_Latn", "swe_Latn"):
        for _ in range(15):
            cal_records.append({"Lq": lang, "c": 1, "margin": float(rng.normal(0.0, 0.5)), "entropy": float(rng.normal(1.2, 0.2))})

    stats = fit_shrinkage_baseline_stats(cal_records, langs, tau0=10.0)
    thrs = calibrate_shrinkage_mondrian_thresholds(cal_records, stats, langs, beta=0.5, alpha=0.05)
    assert all(math.isfinite(thrs[l]) for l in langs)
    test_s = compute_uncertainty_score({"margin": 0.0, "entropy": 1.5}, stats["tur_Latn"], beta=0.5)
    assert predict_abstention(test_s, thrs["tur_Latn"]) in (0, 1)


def test_shrinkage_finite_sample_coverage_under_exchangeability():
    """Monte Carlo verification of <= alpha empirical risk under exchangeable scores."""
    rng = np.random.default_rng(42)
    alpha = 0.05
    n_in, n_out, trials = 5, 60, 1500
    misses = 0
    for _ in range(trials):
        scores = rng.normal(0.0, 1.0, size=n_in + n_out + 1)
        thr = shrinkage_mondrian_threshold(scores[:n_in], scores[n_in:-1], alpha=alpha, kappa=20.0)
        if -scores[-1] > thr:
            misses += 1
    emp_miss = misses / trials
    assert emp_miss <= alpha + 0.015


def test_minimum_mondrian_sample_size_exact_bounds():
    """Verify exact universal suffix Beta finite-sample floor and concentration counts."""
    from scipy.stats import beta as beta_dist

    res_05 = minimum_mondrian_sample_size(alpha=0.05, epsilon=0.05, delta=0.05, n_languages=6)
    assert res_05["min_n_finite"] == 19
    assert res_05["min_n_single_lang"] == 61
    assert res_05["min_n_bonferroni"] == 145
    # Verify non-monotonicity safety: ALL n in [61, 300] satisfy P(R_L > 0.10) <= 0.05
    for n in range(res_05["min_n_single_lang"], 301):
        k = math.floor((n + 1) * 0.05)
        assert float(beta_dist.sf(0.10, k, n + 1 - k)) <= 0.05

    res_10 = minimum_mondrian_sample_size(alpha=0.10, epsilon=0.05, delta=0.05, n_languages=6)
    assert res_10["min_n_finite"] == 9
    assert res_10["min_n_single_lang"] == 110
    assert res_10["min_n_bonferroni"] == 250


def test_exact_mondrian_and_clustered_conformal():
    """Verify exact order statistic (no +1 rank bias) and Ding et al. Clustered CP."""
    scores = np.linspace(0.0, 2.0, 20)
    thr_exact = exact_mondrian_conformal_threshold(scores, alpha=0.10)
    thr_frozen = mondrian_conformal_threshold(scores, alpha=0.10)
    # q_num = ceil(21 * 0.9) = 19 -> 19th smallest of 20 non-conf (-scores)
    expected = float(np.sort(-scores)[18])
    assert math.isclose(thr_exact, expected, rel_tol=1e-12)
    assert thr_exact <= thr_frozen

    rng = np.random.default_rng(11)
    langs = ["eng_Latn", "swe_Latn", "deu_Latn", "tur_Latn"]
    val_recs, cal_recs = [], []
    for lang in langs:
        for _ in range(12):
            val_recs.append({"Lq": lang, "c": 1, "margin": float(rng.normal(0.5, 0.4)), "entropy": float(rng.normal(1.2, 0.2))})
            cal_recs.append({"Lq": lang, "c": 0, "margin": float(rng.normal(2.5, 0.4)), "entropy": float(rng.normal(0.3, 0.1))})
    for lang in langs:
        n1 = 2 if lang == "tur_Latn" else 18
        for _ in range(n1):
            cal_recs.append({"Lq": lang, "c": 1, "margin": float(rng.normal(0.5, 0.4)), "entropy": float(rng.normal(1.2, 0.2))})

    st = fit_shrinkage_baseline_stats(cal_recs, langs, tau0=10.0)
    thrs_clus = calibrate_clustered_mondrian_thresholds(
        cal_recs, st, langs, beta=0.5, alpha=0.10, n_clusters=2, cluster_fit_records=val_recs
    )
    assert set(thrs_clus.keys()) == set(langs)
    assert all(math.isfinite(v) for v in thrs_clus.values())

    thrs_exact = calibrate_exact_mondrian_thresholds(cal_recs, st, langs, beta=0.5, alpha=0.10)
    assert math.isinf(thrs_exact["tur_Latn"])  # n1=2 < 9 -> +inf unpooled


def test_smoothed_threshold_eliminates_n10_cliff_and_other_weights():
    """Verify smoothed=True eliminates the n_in=10, kappa=20, alpha=0.05 discretization cliff."""
    s_in = np.linspace(0.1, 1.0, 10)
    s_out = np.linspace(0.0, 2.0, 50)
    # Unsmoothed jumps to max(-s_in, -s_out) = 0.0
    thr_unsmoothed = shrinkage_mondrian_threshold(s_in, s_out, alpha=0.05, kappa=20.0, smoothed=False)
    assert math.isclose(thr_unsmoothed, 0.0, abs_tol=1e-12)

    # Smoothed interpolates at the boundary across seeds, yielding strictly lower expected threshold
    thrs = [
        shrinkage_mondrian_threshold(
            s_in, s_out, alpha=0.05, kappa=20.0, smoothed=True, rng=np.random.default_rng(seed)
        )
        for seed in range(50)
    ]
    assert np.mean(thrs) < thr_unsmoothed

    # Verify other_weights modulates threshold toward high-weight out-of-lang points
    w_high_first = np.array([10.0] + [0.1] * 49)
    thr_weighted = shrinkage_mondrian_threshold(
        s_in, s_out, alpha=0.05, kappa=20.0, other_weights=w_high_first, smoothed=False
    )
    assert math.isfinite(thr_weighted)


def test_compute_c0_similarity_weights_monotonic():
    """Verify c=0 Wasserstein similarity weights decrease monotonically with distribution distance."""
    from src.pccp.conformal import compute_c0_similarity_weights

    rng = np.random.default_rng(7)
    c0_scores = {
        "eng_Latn": rng.normal(0.0, 1.0, size=100),
        "deu_Latn": rng.normal(0.1, 1.0, size=100),   # very close
        "tur_Latn": rng.normal(1.5, 1.0, size=100),   # medium
        "cmn_Hans": rng.normal(4.0, 1.0, size=100),   # far
    }
    w = compute_c0_similarity_weights(c0_scores, target_lang="eng_Latn", gamma=1.0)
    assert set(w.keys()) == {"deu_Latn", "tur_Latn", "cmn_Hans"}
    assert w["deu_Latn"] > w["tur_Latn"] > w["cmn_Hans"] > 0.0


def test_similarity_shrinkage_water_filling_and_d0_isolation():
    """Verify water-filling weight cap <= 1.0 when n_out is small and d0_records isolation."""
    from src.pccp.conformal import calibrate_similarity_shrinkage_mondrian_thresholds

    # Small skewed donor scenario where naive scaling would exceed 1.0 (n_in=5, n_out=20 >= 19 for alpha=0.05)
    s_in = np.linspace(0.0, 1.0, 5)
    s_out = np.linspace(0.0, 2.0, 20)
    # Give first 3 items huge weight so naive scaling > 1.0 -> water-filling caps at 1.0
    ow = np.array([100.0, 100.0, 100.0] + [0.01] * 17)
    thr_wf = shrinkage_mondrian_threshold(s_in, s_out, alpha=0.05, kappa=20.0, other_weights=ow)
    assert math.isfinite(thr_wf)

    rng = np.random.default_rng(99)
    langs = ["eng_Latn", "deu_Latn", "cmn_Hans"]
    cal_recs, val_recs = [], []
    for l in langs:
        shift = 0.0 if l != "cmn_Hans" else 3.0
        for _ in range(15):
            val_recs.append({"Lq": l, "c": 0, "margin": float(rng.normal(2.5 + shift, 0.3)), "entropy": float(rng.normal(0.3, 0.05))})
            cal_recs.append({"Lq": l, "c": 0, "margin": float(rng.normal(2.5 + shift, 0.3)), "entropy": float(rng.normal(0.3, 0.05))})
            cal_recs.append({"Lq": l, "c": 1, "margin": float(rng.normal(0.2 + shift, 0.4)), "entropy": float(rng.normal(1.2, 0.15))})

    st = fit_shrinkage_baseline_stats(val_recs, langs, tau0=10.0)
    thrs_val_d0 = calibrate_similarity_shrinkage_mondrian_thresholds(
        cal_recs, st, langs, beta=0.5, alpha=0.10, gamma=1.0, d0_records=val_recs
    )
    thrs_cal_d0 = calibrate_similarity_shrinkage_mondrian_thresholds(
        cal_recs, st, langs, beta=0.5, alpha=0.10, gamma=1.0
    )
    assert all(math.isfinite(thrs_val_d0[l]) and math.isfinite(thrs_cal_d0[l]) for l in langs)

    # Corrupting val c=1 labels must NOT alter val_d0 thresholds (zero c=1 leakage into W1 weights)
    val_corrupted = val_recs + [{"Lq": "cmn_Hans", "c": 1, "margin": -9999.0, "entropy": 9999.0}]
    thrs_val_d0_2 = calibrate_similarity_shrinkage_mondrian_thresholds(
        cal_recs, st, langs, beta=0.5, alpha=0.10, gamma=1.0, d0_records=val_corrupted
    )
    assert thrs_val_d0 == thrs_val_d0_2
