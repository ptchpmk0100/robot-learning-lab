"""P1: the linear Kalman filter module. Seams: the public functions of `rll.kalman`, on generated data with a known truth."""
from __future__ import annotations

import numpy as np
import pytest

from rll import kalman as kf

DT, Q_ACC, SIGMA = 0.05, 0.5, 0.01


def _simulate(rng, steps=60, q_filter=Q_ACC, drop=()):
    """One run: truth from the model (white-noise acceleration), noisy position measurements, the filter on them.
    Returns per-step state errors, state covariances, normalised innovations (NIS) of the steps that had a measurement."""
    f, q = kf.constant_velocity(DT, Q_ACC)
    h, r = kf.position_measurement(SIGMA)
    truth = np.zeros(6)
    filt = kf.KalmanFilter(np.zeros(6), np.eye(6) * 1e-6)
    _, q_f = kf.constant_velocity(DT, q_filter)
    errs, covs, nis = [], [], []
    for t in range(steps):
        truth = f @ truth + rng.multivariate_normal(np.zeros(6), q)
        filt.predict(f, q_f)
        if t not in drop:
            z = h @ truth + rng.normal(0, SIGMA, 3)
            nis.append(filt.update(z, h, r).nis)
        errs.append(truth - filt.x)
        covs.append(filt.P.copy())
    return np.array(errs), np.array(covs), np.array(nis)


def _mean_nees(q_filter, runs=200):
    rng = np.random.default_rng(0)
    values = []
    for _ in range(runs):
        e, p, _ = _simulate(rng, q_filter=q_filter)
        values.append([kf.nees(a, b) for a, b in zip(e[5:], p[5:], strict=True)])      # skip the first steps (initial transient)
    return float(np.mean(values)), np.array(values).size


def test_consistent_filter_has_nees_inside_its_bounds():
    mean, count = _mean_nees(Q_ACC)
    lo, hi = kf.chi2_bounds(6, count)
    assert lo < mean < hi, (lo, mean, hi)


def test_overconfident_filter_is_outside_the_bounds():
    """Negative control: Q 100 times too small makes the filter trust its model; the consistency check must fail."""
    mean, count = _mean_nees(Q_ACC / 100)
    lo, hi = kf.chi2_bounds(6, count)
    assert not lo < mean < hi, (lo, mean, hi)


def test_innovations_are_consistent_too():
    rng = np.random.default_rng(1)
    nis = np.concatenate([_simulate(rng)[2][5:] for _ in range(200)])
    lo, hi = kf.chi2_bounds(3, nis.size)
    assert lo < nis.mean() < hi, (lo, nis.mean(), hi)


def test_chi2_bounds_match_scipy():
    stats = pytest.importorskip("scipy.stats")
    for dof, count in ((3, 100), (6, 5000), (6, 11000)):
        lo, hi = kf.chi2_bounds(dof, count)
        assert lo == pytest.approx(stats.chi2.ppf(0.025, dof * count) / count, rel=2e-3)
        assert hi == pytest.approx(stats.chi2.ppf(0.975, dof * count) / count, rel=2e-3)


def test_no_measurement_grows_the_position_uncertainty():
    f, q = kf.constant_velocity(DT, Q_ACC)
    filt = kf.KalmanFilter(np.zeros(6), np.eye(6) * 1e-4)
    before = filt.P[0, 0]
    for _ in range(20):
        filt.predict(f, q)
    assert filt.P[0, 0] > 10 * before


def test_covariance_stays_symmetric_and_positive_definite():
    rng = np.random.default_rng(2)
    f, q = kf.constant_velocity(DT, Q_ACC)
    h, r = kf.position_measurement(SIGMA)
    filt = kf.KalmanFilter(np.zeros(6), np.eye(6))
    for _ in range(2000):
        filt.predict(f, q)
        filt.update(rng.normal(0, 0.1, 3), h, r)
    np.testing.assert_allclose(filt.P, filt.P.T, atol=1e-12)
    assert np.linalg.eigvalsh(filt.P).min() > 0


def test_update_extremes():
    h, _ = kf.position_measurement(SIGMA)
    z = np.array([1.0, 2.0, 3.0])
    sure = kf.KalmanFilter(np.zeros(6), np.eye(6))
    sure.update(z, h, np.eye(3) * 1e-12)
    np.testing.assert_allclose(sure.x[:3], z, atol=1e-6)
    doubtful = kf.KalmanFilter(np.zeros(6), np.eye(6))
    doubtful.update(z, h, np.eye(3) * 1e12)
    np.testing.assert_allclose(doubtful.x, 0, atol=1e-6)


def _discrete_white_noise_q(dt, q):
    """Bar-Shalom's piecewise-constant acceleration Q = q G G' per axis, G = (dt^2/2, dt): rank 3 in 6-D, positive semi-definite."""
    g = np.array([dt ** 2 / 2, dt])
    Q = np.zeros((6, 6))
    for axis in range(3):
        Q[np.ix_([axis, axis + 3], [axis, axis + 3])] = q * np.outer(g, g)
    return Q


def test_rank_deficient_covariances_are_accepted_despite_rounding():
    """A positive semi-definite matrix of lower rank comes out of eigvalsh with eigenvalues like -2e-19; it must still be accepted."""
    Q = _discrete_white_noise_q(0.05, 1.0)
    assert np.linalg.eigvalsh(Q).min() < 0                           # the rounding this test is about
    f, _ = kf.constant_velocity(0.05, 1.0)
    filt = kf.KalmanFilter(np.zeros(6), np.eye(6))
    filt.predict(f, Q)
    v = np.random.default_rng(3).normal(size=(6, 2))
    p0 = v @ v.T * 1e-4                                               # random rank-2 PSD
    assert np.linalg.eigvalsh(p0).min() < 0
    kf.KalmanFilter(np.zeros(6), p0)


def test_a_small_but_real_negative_eigenvalue_is_still_refused():
    """The tolerance is for rounding only, and relative to the matrix's own scale: -1e-9 of the largest entry is a real error, also for a
    matrix whose entries are small."""
    with pytest.raises(ValueError):
        kf.KalmanFilter(np.zeros(6), np.diag([1.0] * 5 + [-1e-9]))
    with pytest.raises(ValueError):
        kf.KalmanFilter(np.zeros(6), np.diag([1e-6] * 5 + [-1e-15]))


def test_bad_shapes_and_values_are_refused():
    with pytest.raises(ValueError):
        kf.KalmanFilter(np.zeros(6), np.eye(5))
    with pytest.raises(ValueError):
        kf.KalmanFilter(np.zeros(6), -np.eye(6))
    filt = kf.KalmanFilter(np.zeros(6), np.eye(6))
    h, r = kf.position_measurement(SIGMA)
    with pytest.raises(ValueError):
        filt.update(np.zeros(2), h, r)
    with pytest.raises(ValueError):
        filt.update(np.array([np.nan, 0, 0]), h, r)
