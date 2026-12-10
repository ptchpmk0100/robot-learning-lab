"""J2 first slice: failure-monitor scores, threshold choice and detection metrics (pure array functions)."""
import numpy as np
import pytest

from rll.failure_monitor import (
    choose_threshold,
    chunk_disagreement,
    evaluate_monitor,
    knn_score,
    mahalanobis_score,
)


def _train(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)) * np.array([1.0, 2.0, 0.5])


def test_mahalanobis_in_distribution_is_lower_than_far_point():
    train = _train()
    near = mahalanobis_score(train, np.zeros(3))
    far = mahalanobis_score(train, np.array([10.0, 0.0, 0.0]))
    assert near.shape == () and far > near * 5


def test_mahalanobis_respects_per_axis_spread():
    train = _train()
    # 2 units on the wide axis (std 2) is about 1 sigma, on the narrow axis (std 0.5) about 4 sigma
    wide = mahalanobis_score(train, np.array([0.0, 2.0, 0.0]))
    narrow = mahalanobis_score(train, np.array([0.0, 0.0, 2.0]))
    assert narrow > 3 * wide


def test_mahalanobis_batch_matches_single_and_handles_singular_cov():
    train = _train()
    obs = np.array([[0.0, 0, 0], [1.0, 1, 1]])
    batch = mahalanobis_score(train, obs)
    assert batch.shape == (2,)
    assert np.allclose(batch[1], mahalanobis_score(train, obs[1]))
    flat = np.c_[train, np.zeros(len(train))]                # a constant column: singular covariance
    assert np.isfinite(mahalanobis_score(flat, np.zeros(4)))


def test_knn_score_is_distance_to_nearest_training_states():
    train = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
    assert knn_score(train, np.array([0.0, 0.0]), k=1) == pytest.approx(0.0)
    assert knn_score(train, np.array([0.0, 0.0]), k=2) == pytest.approx(0.5)
    assert np.allclose(knn_score(train, np.array([[0.0, 3.0], [6.0, 0.0]]), k=1), [3.0, 1.0])


def test_knn_rejects_bad_k_and_dim_mismatch():
    train = np.zeros((3, 2))
    with pytest.raises(ValueError):
        knn_score(train, np.zeros(2), k=4)
    with pytest.raises(ValueError):
        knn_score(train, np.zeros(3), k=1)
    with pytest.raises(ValueError):
        mahalanobis_score(train, np.zeros(3))


def test_chunk_disagreement_on_overlapping_steps_only():
    prev = np.zeros((4, 2))                                   # steps 0..3
    new = np.ones((4, 2))                                     # steps 2..5: overlap is steps 2 and 3
    assert chunk_disagreement(prev, 0, new, 2) == pytest.approx(np.sqrt(2))
    same = chunk_disagreement(prev, 0, np.zeros((4, 2)), 1)
    assert same == pytest.approx(0.0)
    new2 = np.zeros((4, 2))
    new2[0] = [3.0, 4.0]                                      # only the first overlapping step differs
    assert chunk_disagreement(prev, 0, new2, 2) == pytest.approx(2.5)


def test_chunk_disagreement_without_overlap_raises():
    with pytest.raises(ValueError):
        chunk_disagreement(np.zeros((2, 2)), 0, np.zeros((2, 2)), 2)
    with pytest.raises(ValueError):
        chunk_disagreement(np.zeros((2, 2)), 0, np.zeros((2, 3)), 1)


def test_threshold_is_a_quantile_of_calibration_scores_only():
    cal = np.arange(1, 101, dtype=float)                       # 1..100
    thr = choose_threshold(cal, false_alarm_rate=0.05)
    assert np.mean(cal > thr) <= 0.05
    assert thr == pytest.approx(95.0)
    assert choose_threshold(cal, false_alarm_rate=0.0) == pytest.approx(100.0)


def test_threshold_rejects_empty_nonfinite_or_bad_rate():
    with pytest.raises(ValueError):
        choose_threshold(np.array([]), 0.05)
    with pytest.raises(ValueError):
        choose_threshold(np.array([1.0, np.nan]), 0.05)
    with pytest.raises(ValueError):
        choose_threshold(np.array([1.0, 2.0]), 1.0)


def test_evaluate_monitor_detection_lead_time_false_alarm():
    series = [
        np.array([0, 0, 5, 5, 5.0]),    # failed at step 4, first alarm step 2: lead 2
        np.array([0, 0, 0, 0, 5.0]),    # failed at step 3, alarm step 4 is after failure: missed
        np.array([0, 0, 0, 0, 0.0]),    # success, no alarm
        np.array([0, 5, 0, 0, 0.0]),    # success, false alarm
    ]
    out = evaluate_monitor(series, failed=[True, True, False, False], failure_steps=[4, 3, None, None], threshold=1.0)
    assert out["n_failed"] == 2 and out["n_success"] == 2
    assert out["detection_rate"] == pytest.approx(0.5)
    assert out["mean_lead_time_steps"] == pytest.approx(2.0)
    assert out["false_alarm_rate"] == pytest.approx(0.5)


def test_evaluate_monitor_null_monitor_detects_nothing():
    series = [np.zeros(5)] * 4
    out = evaluate_monitor(series, [True, False, True, False], [2, None, 4, None], threshold=0.5)
    assert out["detection_rate"] == 0.0 and out["false_alarm_rate"] == 0.0
    assert out["mean_lead_time_steps"] is None


def test_evaluate_monitor_rejects_inconsistent_inputs():
    with pytest.raises(ValueError):
        evaluate_monitor([np.zeros(3)], [True, False], [1, None], 1.0)
    with pytest.raises(ValueError):
        evaluate_monitor([np.zeros(3)], [True], [None], 1.0)          # failed without a failure step
    with pytest.raises(ValueError):
        evaluate_monitor([np.zeros(3)], [True], [3], 1.0)             # failure step outside the series
    with pytest.raises(ValueError):
        evaluate_monitor([np.array([0.0, np.nan])], [False], [None], 1.0)   # a NaN would never alarm: refuse it
    with pytest.raises(ValueError):
        evaluate_monitor([np.zeros(3)], [False], [None], float("nan"))
