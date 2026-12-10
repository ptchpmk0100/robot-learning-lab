"""J2: failure-monitor scores, threshold choice and detection metrics, as pure functions on arrays.

Two scores per control step:
- out-of-distribution: how far an observation is from the training-demo states (`mahalanobis_score`, `knn_score`);
- action-chunk disagreement: how much a new action chunk disagrees with the previous one on the steps they share
  (`chunk_disagreement`).

`choose_threshold` takes only calibration scores (from successful episodes on rll.seeds.MONITOR_TUNE_SEEDS) and a target
false-alarm rate. `evaluate_monitor` turns per-episode score series and outcomes (read from simulator state by the caller)
into detection rate, lead time and false-alarm rate. Nothing here runs a simulator or reads a file.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _as_train(train_states) -> np.ndarray:
    train = np.asarray(train_states, dtype=float)
    if train.ndim != 2 or len(train) == 0:
        raise ValueError(f"train_states must be a non-empty (N, D) array, got shape {train.shape}")
    if not np.all(np.isfinite(train)):
        raise ValueError("train_states contain non-finite values")
    return train


def _as_obs(obs, dim: int) -> tuple[np.ndarray, bool]:
    o = np.asarray(obs, dtype=float)
    single = o.ndim == 1
    o2 = o[None, :] if single else o
    if o2.ndim != 2 or o2.shape[1] != dim:
        raise ValueError(f"observation dimension {o.shape} does not match training dimension {dim}")
    return o2, single


def mahalanobis_score(train_states, obs, reg: float = 1e-6) -> np.ndarray:
    """Mahalanobis distance of `obs` ((D,) or (M, D)) from the Gaussian fitted to `train_states` (N, D).

    `reg` is added to the covariance diagonal (scaled by its mean variance) so a constant column stays finite.
    Returns a scalar array for one observation, shape (M,) for a batch.
    """
    train = _as_train(train_states)
    o, single = _as_obs(obs, train.shape[1])
    mean = train.mean(axis=0)
    cov = np.atleast_2d(np.cov(train, rowvar=False, bias=True))
    scale = float(np.mean(np.diag(cov))) or 1.0
    cov = cov + reg * scale * np.eye(cov.shape[0])
    inv = np.linalg.pinv(cov)
    d = o - mean
    out = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, inv, d), 0.0))
    return out[0] if single else out


def knn_score(train_states, obs, k: int = 1) -> np.ndarray:
    """Mean Euclidean distance from `obs` ((D,) or (M, D)) to its `k` nearest training states."""
    train = _as_train(train_states)
    if not 1 <= k <= len(train):
        raise ValueError(f"k must be in 1..{len(train)}, got {k}")
    o, single = _as_obs(obs, train.shape[1])
    dist = np.linalg.norm(o[:, None, :] - train[None, :, :], axis=2)
    nearest = np.partition(dist, k - 1, axis=1)[:, :k]
    out = nearest.mean(axis=1)
    return out[0] if single else out


def chunk_disagreement(prev_chunk, prev_start: int, new_chunk, new_start: int) -> float:
    """Mean L2 distance between two action chunks on the control steps both cover.

    A chunk (H, A) starting at step s covers steps s..s+H-1. Raises if the chunks share no step or differ in action size.
    """
    p = np.asarray(prev_chunk, dtype=float)
    n = np.asarray(new_chunk, dtype=float)
    if p.ndim != 2 or n.ndim != 2 or p.shape[1] != n.shape[1]:
        raise ValueError(f"chunks must be (H, A) with the same A, got {p.shape} and {n.shape}")
    lo = max(prev_start, new_start)
    hi = min(prev_start + len(p), new_start + len(n))
    if hi <= lo:
        raise ValueError(f"chunks starting at {prev_start} and {new_start} share no step")
    a = p[lo - prev_start:hi - prev_start]
    b = n[lo - new_start:hi - new_start]
    return float(np.linalg.norm(a - b, axis=1).mean())


def choose_threshold(calibration_scores, false_alarm_rate: float) -> float:
    """Smallest calibration score with at most `false_alarm_rate` of the calibration scores strictly above it.

    The calibration scores come only from the tuning block (rll.seeds.MONITOR_TUNE_SEEDS), never from scoring seeds.
    """
    cal = np.asarray(calibration_scores, dtype=float).ravel()
    if cal.size == 0:
        raise ValueError("no calibration scores")
    if not np.all(np.isfinite(cal)):
        raise ValueError("calibration scores contain non-finite values")
    if not 0.0 <= false_alarm_rate < 1.0:
        raise ValueError(f"false_alarm_rate must be in [0, 1), got {false_alarm_rate}")
    s = np.sort(cal)
    n_allowed_above = int(np.floor(false_alarm_rate * s.size))
    return float(s[s.size - 1 - n_allowed_above])


def evaluate_monitor(score_series: Sequence, failed: Sequence[bool], failure_steps: Sequence, threshold: float) -> dict:
    """Detection rate, mean lead time and false-alarm rate of a threshold on per-episode score series.

    An alarm is the first step whose score is strictly above `threshold`. A failed episode is detected when its first alarm
    is at or before its failure step; lead time is failure step minus alarm step. A successful episode with any alarm is a
    false alarm. Outcomes and failure steps are read from simulator state by the caller.
    """
    if not (len(score_series) == len(failed) == len(failure_steps)):
        raise ValueError("score_series, failed and failure_steps must have the same length")
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    detected, leads, false_alarms = 0, [], 0
    n_failed = n_success = 0
    for i, (s, f, step) in enumerate(zip(score_series, failed, failure_steps)):
        s = np.asarray(s, dtype=float).ravel()
        if not np.all(np.isfinite(s)):
            raise ValueError(f"episode {i}: score series has non-finite values (a NaN would never raise an alarm)")
        above = np.flatnonzero(s > threshold)
        first = int(above[0]) if above.size else None
        if f:
            if step is None or not 0 <= int(step) < s.size:
                raise ValueError(f"episode {i}: failed needs a failure step inside its series of {s.size}, got {step}")
            n_failed += 1
            if first is not None and first <= int(step):
                detected += 1
                leads.append(int(step) - first)
        else:
            n_success += 1
            false_alarms += first is not None
    return {
        "n_failed": n_failed,
        "n_success": n_success,
        "detection_rate": detected / n_failed if n_failed else None,
        "mean_lead_time_steps": float(np.mean(leads)) if leads else None,
        "false_alarm_rate": false_alarms / n_success if n_success else None,
    }
