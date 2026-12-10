"""A small linear Kalman filter, shared by the cube tracker here (P1, E level 5) and the second project (path P level 3).

No dependency beyond numpy. The covariance update uses the Joseph form, so it stays symmetric and positive definite. Consistency
tools: `nees` (error against the filter's own covariance), the innovation's normalised square (`Update.nis`) and `chi2_bounds`
(the interval a mean of such values should fall in when the filter is consistent).
"""
from __future__ import annotations

from math import sqrt
from statistics import NormalDist
from typing import NamedTuple

import numpy as np


class Update(NamedTuple):
    innovation: np.ndarray
    S: np.ndarray                    # innovation covariance
    nis: float                       # innovation' S^-1 innovation, chi-square with len(z) degrees of freedom if consistent


PSD_TOLERANCE = 1e-12                # relative to the largest entry: eigvalsh rounding is about 1e-16 of it, a real error far larger


def _checked_covariance(P, n: int, name: str) -> np.ndarray:
    """A rank-deficient positive semi-definite matrix (for example the discrete white-noise Q = q G G') comes out of eigvalsh with
    eigenvalues like -2e-19, so the smallest eigenvalue is compared with a tolerance relative to the matrix's own scale, not with 0."""
    P = np.asarray(P, float)
    if P.shape != (n, n):
        raise ValueError(f"{name} must be {n}x{n}, got {P.shape}")
    if not np.all(np.isfinite(P)) or not np.allclose(P, P.T, atol=1e-12):
        raise ValueError(f"{name} must be finite, symmetric and positive semi-definite")
    sym = (P + P.T) / 2
    if np.linalg.eigvalsh(sym).min() < -PSD_TOLERANCE * np.abs(sym).max():
        raise ValueError(f"{name} must be finite, symmetric and positive semi-definite")
    return sym


class KalmanFilter:
    def __init__(self, x0, P0) -> None:
        self.x = np.asarray(x0, float).copy()
        if self.x.ndim != 1 or not np.all(np.isfinite(self.x)):
            raise ValueError("x0 must be a finite vector")
        self.P = _checked_covariance(P0, self.x.size, "P0").copy()

    def predict(self, F, Q) -> None:
        n = self.x.size
        F = np.asarray(F, float)
        if F.shape != (n, n) or not np.all(np.isfinite(F)):
            raise ValueError(f"F must be a finite {n}x{n} matrix")
        Q = _checked_covariance(Q, n, "Q")
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z, H, R) -> Update:
        z, H = np.asarray(z, float), np.asarray(H, float)
        if z.ndim != 1 or not np.all(np.isfinite(z)):
            raise ValueError("z must be a finite vector")
        if H.shape != (z.size, self.x.size) or not np.all(np.isfinite(H)):
            raise ValueError(f"H must be a finite {z.size}x{self.x.size} matrix")
        R = _checked_covariance(R, z.size, "R")
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T                      # P H' S^-1 (S and P are symmetric)
        self.x = self.x + K @ y
        eye = np.eye(self.x.size) - K @ H
        self.P = eye @ self.P @ eye.T + K @ R @ K.T               # Joseph form
        self.P = (self.P + self.P.T) / 2
        return Update(y, S, float(y @ np.linalg.solve(S, y)))


def constant_velocity(dt: float, q: float) -> tuple[np.ndarray, np.ndarray]:
    """F and Q of a 3-D constant-velocity model, state (x, y, z, vx, vy, vz), white-noise acceleration of spectral density q."""
    f = np.eye(6)
    f[:3, 3:] = np.eye(3) * dt
    q_axis = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    Q = np.zeros((6, 6))
    for axis in range(3):
        idx = [axis, axis + 3]
        Q[np.ix_(idx, idx)] = q_axis
    return f, Q


def position_measurement(sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """H and R for a direct measurement of (x, y, z) with independent noise of standard deviation sigma."""
    if not sigma > 0:
        raise ValueError("sigma must be positive")
    h = np.zeros((3, 6))
    h[:, :3] = np.eye(3)
    return h, np.eye(3) * sigma ** 2


def nees(error, P) -> float:
    """Normalised estimation error squared: error' P^-1 error (chi-square with len(error) degrees of freedom if consistent)."""
    error = np.asarray(error, float)
    return float(error @ np.linalg.solve(np.asarray(P, float), error))


def chi2_bounds(dof: int, count: int, level: float = 0.95) -> tuple[float, float]:
    """The central `level` interval of the mean of `count` independent chi-square(dof) values. Wilson-Hilferty approximation of
    the chi-square quantile with dof*count degrees of freedom (a test compares it with scipy).

    The values must be independent across the count, or the interval is too narrow. That holds for the NIS of one run over time (the
    innovations of a consistent filter are white) and for one NEES value per independent run; it does not hold for the NEES of one run
    over time, whose errors carry from step to step."""
    if dof < 1 or count < 1 or not 0 < level < 1:
        raise ValueError("dof and count must be at least 1 and level in (0, 1)")
    k = dof * count
    normal = NormalDist()

    def quantile(p: float) -> float:
        z = normal.inv_cdf(p)
        return k * (1 - 2 / (9 * k) + z * sqrt(2 / (9 * k))) ** 3 / count
    return quantile((1 - level) / 2), quantile(1 - (1 - level) / 2)
