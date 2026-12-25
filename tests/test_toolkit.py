"""Unit tests for the open-source PCCP toolkit API."""
import warnings

import numpy as np
import pytest

import src.pccp.toolkit as toolkit_mod
from src.pccp.stats import fit_ridge_logistic_probe, predict_ridge_logistic_probe, predict_ridge_logits
from src.pccp.toolkit import AdaptiveShrinkageConformal, MultiDepthContrastiveProbe


def test_multidepth_probe_and_conformal_roundtrip() -> None:
    rng = np.random.default_rng(42)
    n, d = 120, 16
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    h_mid = rng.normal(0, 1, size=(n, d)) + y[:, None] * 1.5
    h_last = rng.normal(0, 1, size=(n, d)) + y[:, None] * 2.0

    probe = MultiDepthContrastiveProbe(C=1.0).fit(h_mid, h_last, y)
    logits = probe.decision_function(h_mid, h_last)
    probs = probe.predict_proba(h_mid, h_last)
    assert logits.shape == (n,)
    assert probs.shape == (n,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert logits[y == 1].mean() > logits[y == 0].mean()

    cal_scores = {
        "eng": logits[y == 1][:25],
        "swe": logits[y == 1][25:50],
        "rus": logits[y == 1][50:],
    }
    conformal = AdaptiveShrinkageConformal(alpha=0.05).fit(cal_scores)
    assert isinstance(conformal.min_n_stable, int) and conformal.min_n_stable == 61
    assert set(conformal.thresholds.keys()) == {"eng", "swe", "rus"}
    assert conformal.should_abstain(float(logits[y == 1].max()), "eng") is True

    # Verify CBR <= alpha on both unshifted and negatively shifted distributions
    for shift in (0.0, -10.0):
        rng_s = np.random.default_rng(123)
        cal_s = {lang: rng_s.normal(shift + 2.0, 1.0, size=500) for lang in ("eng", "swe", "rus")}
        test_s = rng_s.normal(shift + 2.0, 1.0, size=2000)
        conf = AdaptiveShrinkageConformal(alpha=0.05).fit(cal_s)
        abstained = np.array([conf.should_abstain(float(s), "eng") for s in test_s], dtype=bool)
        cbr = 1.0 - float(abstained.mean())
        assert cbr <= 0.08, f"CBR={cbr:.3f} exceeded bound under shift={shift}"


def test_extreme_logit_stability() -> None:
    # Mixed near-margin + far-separable samples ensure |z| > 30 during L-BFGS-B optimization
    rng = np.random.default_rng(7)
    n_core = 20
    y_core = np.array([0] * n_core + [1] * n_core, dtype=np.int64)
    h_mid_core = rng.normal(0.0, 0.5, size=(2 * n_core, 4)) + np.where(y_core[:, None] == 1, 0.4, -0.4)
    h_last_core = rng.normal(0.0, 0.5, size=(2 * n_core, 4)) + np.where(y_core[:, None] == 1, 0.4, -0.4)

    # Add far-separated samples so standardized features span > 20x the margin
    y_far = np.array([0, 1], dtype=np.int64)
    h_mid_far = np.array([[-25.0] * 4, [25.0] * 4], dtype=np.float64)
    h_last_far = np.array([[-25.0] * 4, [25.0] * 4], dtype=np.float64)

    y = np.concatenate([y_core, y_far])
    h_mid = np.vstack([h_mid_core, h_mid_far])
    h_last = np.vstack([h_last_core, h_last_far])

    probe = MultiDepthContrastiveProbe(C=100.0, max_iter=500).fit(h_mid, h_last, y)
    logits = probe.decision_function(h_mid, h_last)
    assert np.all(np.isfinite(logits))
    assert np.max(np.abs(logits[-2:])) > 30.0
    assert logits[-1] > 30.0 and logits[-2] < -30.0

    # Extreme out-of-range inputs producing |z| > 1000 must stay overflow-safe without warnings
    h_mid_ext = np.array([[-1e4] * 4, [1e4] * 4], dtype=np.float64)
    h_last_ext = np.array([[-1e4] * 4, [1e4] * 4], dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        z_ext = probe.decision_function(h_mid_ext, h_last_ext)
        p_ext = probe.predict_proba(h_mid_ext, h_last_ext)
        p_stats = predict_ridge_logistic_probe(probe.probe_, np.concatenate([h_mid_ext, h_last_ext], axis=1))
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns
    assert z_ext[0] < -1000.0 and z_ext[1] > 1000.0
    assert np.allclose(p_ext, [0.0, 1.0], atol=1e-12)
    assert np.allclose(p_stats, [0.0, 1.0], atol=1e-12)


def test_sample_weight_and_validation() -> None:
    rng = np.random.default_rng(11)
    n, d = 40, 6
    y = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    h_mid = rng.normal(size=(n, d)) + y[:, None] * 0.5
    h_last = rng.normal(size=(n, d)) + y[:, None] * 0.5

    p_unw = MultiDepthContrastiveProbe(C=1.0).fit(h_mid, h_last, y)
    p_ones = MultiDepthContrastiveProbe(C=1.0).fit(h_mid, h_last, y, sample_weight=np.ones(n))
    assert np.allclose(p_unw.coef_, p_ones.coef_)
    assert np.isclose(p_unw.intercept_, p_ones.intercept_)

    # Heavily weighting class 1 must shift the intercept upward
    w_pos = np.where(y == 1, 20.0, 1.0)
    p_weighted = MultiDepthContrastiveProbe(C=1.0).fit(h_mid, h_last, y, sample_weight=w_pos)
    assert p_weighted.intercept_ > p_unw.intercept_ + 0.5

    # Invalid sample_weight checks
    for bad_w in (
        np.full(n, -0.1),
        np.array([np.nan] + [1.0] * (n - 1)),
        np.array([np.inf] + [1.0] * (n - 1)),
        np.ones((n, 1)),
        np.ones(n - 1),
    ):
        with pytest.raises(ValueError):
            MultiDepthContrastiveProbe().fit(h_mid, h_last, y, sample_weight=bad_w)
        with pytest.raises(ValueError):
            fit_ridge_logistic_probe(np.concatenate([h_mid, h_last], axis=1), y, sample_weight=bad_w)


def test_max_iter_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(19)
    h_mid = rng.normal(size=(30, 8))
    h_last = rng.normal(size=(30, 8))
    y = np.array([0] * 15 + [1] * 15, dtype=np.int64)

    calls: list[dict] = []
    orig_fit = fit_ridge_logistic_probe

    def _spy(X_train, y_train, c_reg=1.0, sample_weight=None, max_iter=250):
        calls.append({"c_reg": c_reg, "max_iter": max_iter, "shape": X_train.shape})
        return orig_fit(X_train, y_train, c_reg=c_reg, sample_weight=sample_weight, max_iter=max_iter)

    monkeypatch.setattr(toolkit_mod, "fit_ridge_logistic_probe", _spy)
    probe = MultiDepthContrastiveProbe(C=0.25, max_iter=17).fit(h_mid, h_last, y)
    assert calls == [{"c_reg": 0.25, "max_iter": 17, "shape": (30, 16)}]
    assert probe.coef_.shape == (16,)


def test_single_class_trivial_probe() -> None:
    rng = np.random.default_rng(5)
    h_mid = rng.normal(size=(12, 4))
    h_last = rng.normal(size=(12, 5))

    for label_val, expected_sign in ((1, 1.0), (0, -1.0)):
        y = np.full(12, label_val, dtype=np.int64)
        sw = np.linspace(1.0, 2.0, 12)
        probe = MultiDepthContrastiveProbe(C=1.0).fit(h_mid, h_last, y, sample_weight=sw)
        assert probe.probe_ is not None and probe.probe_.get("trivial") is True
        assert probe.coef_.shape == (9,)
        assert np.all(probe.coef_ == 0.0)
        assert np.isfinite(probe.intercept_) and probe.intercept_ * expected_sign > 0.0

        logits = probe.decision_function(h_mid, h_last)
        probs = probe.predict_proba(h_mid, h_last)
        assert logits.shape == (12,) and np.all(np.isfinite(logits))
        assert np.allclose(logits, probe.intercept_)
        expected_p = 1.0 / (1.0 + np.exp(-logits))
        assert np.allclose(probs, expected_p)

        # Also verify direct predict_ridge_logits agreement
        X = np.concatenate([h_mid, h_last], axis=1)
        assert np.allclose(predict_ridge_logits(probe.probe_, X), logits)


def test_shape_and_feature_width_validation() -> None:
    rng = np.random.default_rng(31)
    h_mid = rng.normal(size=(20, 4))
    h_last = rng.normal(size=(20, 6))
    y = np.array([0] * 10 + [1] * 10, dtype=np.int64)

    unfitted = MultiDepthContrastiveProbe()
    with pytest.raises(RuntimeError):
        unfitted.decision_function(h_mid, h_last)
    with pytest.raises(RuntimeError):
        unfitted.predict_proba(h_mid, h_last)

    # Fit-time validation
    with pytest.raises(ValueError):
        MultiDepthContrastiveProbe().fit(h_mid[:, 0], h_last, y)
    with pytest.raises(ValueError):
        MultiDepthContrastiveProbe().fit(np.empty((0, 4)), np.empty((0, 6)), np.empty((0,)))
    with pytest.raises(ValueError):
        MultiDepthContrastiveProbe().fit(h_mid[:10], h_last, y[:10])
    with pytest.raises(ValueError):
        MultiDepthContrastiveProbe().fit(h_mid, h_last, y[:10])
    with pytest.raises(ValueError):
        MultiDepthContrastiveProbe().fit(h_mid, h_last, y[:, None])

    probe = MultiDepthContrastiveProbe().fit(h_mid, h_last, y)
    assert probe.mean_mid_.shape == (4,) and probe.mean_last_.shape == (6,)

    # Score-time validation (including swapped widths whose sum equals d_mid + d_last)
    with pytest.raises(ValueError):
        probe.decision_function(h_mid[:, 0], h_last)
    with pytest.raises(ValueError):
        probe.decision_function(h_mid[:5], h_last)
    with pytest.raises(ValueError):
        probe.decision_function(rng.normal(size=(5, 6)), rng.normal(size=(5, 4)))
    with pytest.raises(ValueError):
        probe.predict_proba(rng.normal(size=(5, 5)), rng.normal(size=(5, 5)))

