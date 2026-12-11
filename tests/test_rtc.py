"""P5-06 (D4): real-time chunking by guided inpainting (Black et al. 2025, arXiv 2506.07339, Eqs. 2-5 and Algorithm 1,
checked on the arXiv HTML page on 2026-12-10), tested with fake velocity functions whose Jacobians are known."""
import math

import numpy as np
import pytest

from rll.flow_sampler import sample
from rll.rtc import guidance_limit, guided_chunk, soft_mask

H, ACT = 20, 4
OBS = np.zeros((1, 6), np.float32)


class HalfwayVelocity:
    """v(a) = k (T - a): a linear velocity with a known VJP, e^T dv/da = -k e."""

    def __init__(self, target, k=0.5):
        self.target, self.k = np.asarray(target, np.float32), np.float32(k)

    def __call__(self, obs, a, t):
        return (self.k * (self.target - a)).astype(np.float32)

    def vjp(self, obs, a, t, e):
        return self(obs, a, t), (-self.k * np.asarray(e, np.float32)).astype(np.float32)


def rng_chunk(seed, shape=(1, H, ACT)):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_soft_mask_follows_equation_5():
    d, s = 3, 10
    w = soft_mask(d, s, H)
    assert w.shape == (H,) and np.all(w[:d] == 1.0) and np.all(w[H - s:] == 0.0)
    for i in range(d, H - s):
        c = (H - s - i) / (H - s - d + 1)
        assert w[i] == pytest.approx(c * (math.exp(c) - 1) / (math.e - 1), rel=1e-12)
    assert np.all(np.diff(w) <= 0) and 0 < w[d] < 1


def test_guidance_limit_is_equation_2_clipped_at_beta():
    beta = 5.0
    assert guidance_limit(0.0, beta) == beta                     # infinite at tau = 0, clipped
    for tau in (0.3, 0.6, 0.9):
        r2 = (1 - tau) ** 2 / (tau ** 2 + (1 - tau) ** 2)
        assert guidance_limit(tau, beta) == pytest.approx(min(beta, (1 - tau) / (tau * r2)))
    assert guidance_limit(0.9, beta) < beta


@pytest.mark.parametrize("d", [0, 2, 5])
def test_the_first_d_actions_equal_the_frozen_ones_exactly(d):
    previous = rng_chunk(1)[0]
    out = guided_chunk(HalfwayVelocity(rng_chunk(2)), OBS, previous, d, 10, None, 5.0, noise=rng_chunk(3), steps=10)
    assert out.shape == (1, H, ACT) and np.array_equal(out[0, :d], previous[:d])


@pytest.mark.parametrize("beta,weights", [(0.0, None), (5.0, np.zeros(H))])
def test_zero_guidance_equals_plain_sampling(beta, weights):
    v, noise, previous = HalfwayVelocity(rng_chunk(2)), rng_chunk(3), rng_chunk(1)[0]
    plain = sample(v, OBS, noise, 10)
    assert np.array_equal(guided_chunk(v, OBS, previous, 0, 10, weights, beta, noise=noise, steps=10), plain)
    assert np.array_equal(guided_chunk(v, OBS, previous, 4, 10, weights, beta, noise=noise, steps=10)[:, 4:],
                          plain[:, 4:])


def test_one_guided_step_matches_algorithm_1_by_hand():
    k, beta, d, s = 0.5, 5.0, 3, 10
    target, noise, y = rng_chunk(2), rng_chunk(3), rng_chunk(1)[0]
    out = guided_chunk(HalfwayVelocity(target, k), OBS, y, d, s, None, beta, noise=noise, steps=1)
    a, tau = noise.astype(np.float64), 0.0
    v = k * (target - a)
    a1 = a + (1 - tau) * v                                       # Eq. 3
    e = (y[None] - a1) * soft_mask(d, s, H)[None, :, None]       # Algorithm 1, line 28
    g = e * (1 - (1 - tau) * k)                                  # line 29: d a1 / d a = (1 - (1 - tau) k) I
    expected = a + (v + beta * g)                                # line 30, one step, limit clipped to beta at tau = 0
    expected[0, :d] = y[:d]
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_guidance_pulls_the_overlap_toward_the_previous_chunk():
    v, noise, y = HalfwayVelocity(rng_chunk(2), k=1.0), rng_chunk(3), rng_chunk(1)[0]
    d, s = 2, 10
    plain = sample(v, OBS, noise, 10)
    guided = guided_chunk(v, OBS, y, d, s, None, 5.0, noise=noise, steps=10)
    overlap = slice(d, H - s)
    assert np.abs(guided[0, overlap] - y[overlap]).mean() < np.abs(plain[0, overlap] - y[overlap]).mean()
    np.testing.assert_allclose(guided[0, H - s:], plain[0, H - s:], atol=0.5)    # weight 0 there: only coupled moves


def test_a_previous_tail_shorter_than_the_chunk_is_padded_with_zero_weight():
    v, noise, y = HalfwayVelocity(rng_chunk(2)), rng_chunk(3), rng_chunk(1)[0]
    ones, n = np.ones(H), H - 10
    short = guided_chunk(v, OBS, y[:n], 2, 10, ones, 5.0, noise=noise, steps=5)
    cut = guided_chunk(v, OBS, y, 2, 10, np.r_[np.ones(n), np.zeros(H - n)], 5.0, noise=noise, steps=5)
    full = guided_chunk(v, OBS, y, 2, 10, ones, 5.0, noise=noise, steps=5)
    assert np.array_equal(short, cut)                  # the missing moves get weight 0, whatever `weights` said
    assert not np.allclose(short[0, n:], full[0, n:])  # and weight 1 there would have changed them


@pytest.mark.parametrize("d,s", [(10, 10), (-1, 5), (0, 0), (0, H + 1), (6, 15)])
def test_impossible_settings_are_refused(d, s):
    with pytest.raises(ValueError):
        guided_chunk(HalfwayVelocity(rng_chunk(2)), OBS, rng_chunk(1)[0], d, s, None, 5.0, noise=rng_chunk(3), steps=5)


class TinyNet:
    """A torch stand-in with `velocity(obs, a, t)`, non-linear in a, for the autograd VJP."""

    def __init__(self):
        import torch
        self.w = torch.as_tensor(np.random.default_rng(5).standard_normal((ACT, ACT)).astype(np.float32))

    def eval(self):
        return self

    def velocity(self, obs, a, t):
        import torch
        return torch.tanh(a @ self.w) * (1.0 + t[:, None, None]) + obs[:, None, :1]


def test_the_torch_vjp_matches_finite_differences():
    from rll.rtc import TorchVelocity
    v = TorchVelocity(TinyNet())
    a, e, t = rng_chunk(7).astype(np.float64), rng_chunk(8), np.array([0.3], np.float32)
    _, g = v.vjp(OBS, a, t, e)
    eps, numeric = 1e-3, np.zeros_like(a)
    for idx in [(0, 0, 0), (0, 5, 2), (0, 19, 3)]:
        up, down = a.copy(), a.copy()
        up[idx] += eps
        down[idx] -= eps
        numeric[idx] = ((v(OBS, up, t) - v(OBS, down, t)) * e).sum() / (2 * eps)
        assert g[idx] == pytest.approx(numeric[idx], rel=1e-2, abs=1e-3)


def test_flow_chunks_without_guidance_keep_the_frozen_moves_and_otherwise_sample_plainly():
    from rll.rtc import FlowChunks
    y_mean, y_std = np.array([0.01, -0.02, 0.0]), np.array([0.05, 0.05, 0.02])
    policy = FlowChunks(HalfwayVelocity(rng_chunk(2)), rng_chunk(3)[0], 10, y_mean, y_std, 4.0, beta=0.0)
    x = np.zeros((1, 6), np.float32)
    plain = policy(x)
    previous = plain[0, 3:] + 0.01                       # a different chunk, already in metres and logits
    guided = policy.guided(x, previous, 2, 10)
    np.testing.assert_allclose(guided[0, :2], previous[:2], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(guided[0, 2:], plain[0, 2:])
