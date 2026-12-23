import numpy as np
import pytest
from medcal.metrics import compute_metrics


def test_one_perfect_prediction():
    result = compute_metrics([[1, 0, 0, 0]], [0])
    assert result["accuracy"] == 1.0
    assert result["ece"] == 0.0
    assert result["brier"] == 0.0


def test_confidently_wrong():
    result = compute_metrics([[1, 0, 0, 0]], [1])
    assert result["accuracy"] == 0
    assert result["ece"] == 1
    assert result["brier"] == 2


def test_uniform_distribution():
    result = compute_metrics(np.full((4, 4), 0.25), [0, 1, 2, 3])
    assert result["brier"] == pytest.approx(0.75)
    assert result["accuracy"] == 0.25  # argmax breaks ties toward first option


def test_invalid_distribution_rejected():
    with pytest.raises(ValueError):
        compute_metrics([[0.5, 0.5, 0.5, 0.5]], [0])


def test_mcnemar_exact():
    from medcal.metrics import mcnemar_exact
    assert mcnemar_exact([1, 0], [1, 0]) == (0, 0, 1.0)
    only_a, only_b, p = mcnemar_exact([1] * 10 + [0] * 16, [0] * 10 + [1] * 16)
    assert (only_a, only_b) == (10, 16)
    assert p == pytest.approx(0.327, abs=1e-3)  # matches the notebook's prefill comparison


def _synthetic(n=20000, true_t=2.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, size=(n, 4))
    model_p = np.exp(z) / np.exp(z).sum(1, keepdims=True)           # what the model reports
    true_p = np.exp(z / true_t) / np.exp(z / true_t).sum(1, keepdims=True)  # how answers really behave
    y = np.array([rng.choice(4, p=row) for row in true_p])
    return model_p, y


def test_temperature_identity_and_accuracy_unchanged():
    from medcal.metrics import apply_temperature
    p, y = _synthetic(n=500)
    assert np.allclose(apply_temperature(p, 1.0), p)
    assert (apply_temperature(p, 3.0).argmax(1) == p.argmax(1)).all()


def test_fit_temperature_recovers_overconfidence():
    from medcal.metrics import apply_temperature, fit_temperature
    p, y = _synthetic(true_t=2.0)
    t = fit_temperature(p, y)
    assert t == pytest.approx(2.0, rel=0.1)
    assert compute_metrics(apply_temperature(p, t), y)["ece"] < compute_metrics(p, y)["ece"]


def test_bootstrap_intervals():
    from medcal.metrics import bootstrap_ci, paired_bootstrap_diff
    p, y = _synthetic(n=400)
    ci = bootstrap_ci(p, y, n_boot=200)
    for point, lo, hi in ci.values():
        assert lo <= point <= hi
    d = paired_bootstrap_diff(p, p, y, n_boot=50)
    assert all(v == (0.0, 0.0, 0.0) for v in d.values())


def test_prior_correction_removes_letter_preference():
    from medcal.metrics import apply_prior_correction, estimate_prior
    P = np.array([[0.4, 0.4, 0.1, 0.1], [0.1, 0.4, 0.1, 0.4], [0.4, 0.1, 0.1, 0.4]])
    Q = apply_prior_correction(P, estimate_prior(P))
    assert np.allclose(Q.sum(1), 1)
    assert np.allclose(estimate_prior(P)[2], 0.1)
    assert Q[:, 2].mean() > P[:, 2].mean()  # the avoided letter gets boosted


def test_fit_bias_temperature_recovers_offsets():
    from medcal.metrics import apply_bias_temperature, fit_bias_temperature
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 4, n)
    logits = rng.normal(0, 1, (n, 4)); logits[np.arange(n), y] += 1.5
    true_b = np.array([0.5, 0.5, -1.5, 0.5])  # the model avoids "C"
    P0 = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    P = apply_bias_temperature(P0, 0.5, true_b)  # sharpen x2 and push C down
    T0, b0 = fit_bias_temperature(P0, y)
    T, b = fit_bias_temperature(P, y)
    assert abs(b0).max() < 0.1                     # no letter bias in the clean data
    assert abs(T - 2 * T0) < 0.05 * T             # undoes the x2 sharpening exactly
    expected_c_boost = 2.0 / T                     # C was pushed down by 2.0 relative to the others
    assert abs((b[2] - b[[0, 1, 3]].mean()) - expected_c_boost) < 0.1
    Q = apply_bias_temperature(P, T, b)
    assert compute_metrics(Q, y)["ece"] < compute_metrics(P, y)["ece"]


def test_posthoc_maps_fix_overconfidence_and_stay_valid():
    from medcal.metrics import (fit_histogram_binning, fit_isotonic, fit_matrix_scaling, fit_temperature,
                                fit_vector_scaling, apply_temperature)
    P, y = _synthetic(n=6000, true_t=2.0, seed=1)
    Pf, yf, Pt, yt = P[:3000], y[:3000], P[3000:], y[3000:]
    raw = compute_metrics(Pt, yt)["ece"]
    T = fit_temperature(Pf, yf)
    temp = compute_metrics(apply_temperature(Pt, T), yt)["ece"]
    for fit in (fit_vector_scaling, fit_matrix_scaling, fit_histogram_binning, fit_isotonic):
        Q = fit(Pf, yf)(Pt)
        assert Q.shape == Pt.shape and np.allclose(Q.sum(1), 1) and (Q > 0).all()
        assert compute_metrics(Q, yt)["ece"] < raw / 2
    assert temp < raw / 2


def test_vector_scaling_identity_on_calibrated_data():
    from medcal.metrics import fit_vector_scaling
    P, y = _synthetic(n=20000, true_t=1.0, seed=2)
    Q = fit_vector_scaling(P, y)(P)
    assert np.abs(Q - P).max() < 0.05


def test_loss_gradients_match_finite_differences():
    from medcal.calibrate import loss_gradients
    rng = np.random.default_rng(3)
    z = rng.normal(size=(5, 4)); y = rng.integers(0, 4, 5)
    sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)
    g_ce, g_br = loss_gradients(sm(z), y)
    Y = np.eye(4)[y]; eps = 1e-6
    for i in range(5):
        for j in range(4):
            zp, zm = z.copy(), z.copy(); zp[i, j] += eps; zm[i, j] -= eps
            ce = lambda zz: -np.log(sm(zz)[i, y[i]])
            br = lambda zz: ((sm(zz)[i] - Y[i]) ** 2).sum()
            assert abs((ce(zp) - ce(zm)) / (2 * eps) - g_ce[i, j]) < 1e-5
            assert abs((br(zp) - br(zm)) / (2 * eps) - g_br[i, j]) < 1e-5
