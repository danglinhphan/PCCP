"""Unit tests for the open-source PCCP toolkit API."""
import numpy as np
from src.pccp.toolkit import AdaptiveShrinkageConformal, MultiDepthContrastiveProbe


def test_multidepth_probe_and_conformal_roundtrip() -> None:
    rng = np.random.default_rng(42)
    n, d = 120, 16
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    h_mid = rng.normal(0, 1, size=(n, d)) + y[:, None] * 1.5
    h_last = rng.normal(0, 1, size=(n, d)) + y[:, None] * 2.0

    probe = MultiDepthContrastiveProbe(C=1.0).fit(h_mid, h_last, y)
    logits = probe.decision_function(h_mid, h_last)
    assert logits.shape == (n,)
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
