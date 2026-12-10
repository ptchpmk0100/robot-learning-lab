"""J4: the discrete-time barrier filter, through its public interface, on kinematics whose answer is known."""
import numpy as np
import pytest

from rll.barrier_filter import BarrierFilter

LOW, HIGH = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
M = np.array([[1.0, 0.5, 0.0, 0.0, 0.2],
              [0.0, 1.0, 0.3, 0.0, 0.0],
              [0.2, 0.0, 0.0, 1.0, 0.1]])          # a linear arm: gripper = M q, five joints


def linear(q):
    return M @ np.asarray(q, float)


def planar(q):
    """A two-link planar arm (links 0.6 and 0.5) in x, y; z follows the third joint. Nonlinear."""
    a, b, c = q
    return np.array([0.6 * np.cos(a) + 0.5 * np.cos(a + b), 0.6 * np.sin(a) + 0.5 * np.sin(a + b), c])


def h_min(p, low=LOW, high=HIGH):
    return float(np.min(np.concatenate([p - np.array(low), np.array(high) - p])))


def test_a_safe_command_is_left_unchanged():
    f = BarrierFilter(linear, LOW, HIGH, gamma=0.3)
    q = np.linalg.lstsq(M, np.array([0.5, 0.5, 0.5]), rcond=None)[0]
    command = q + 0.01
    assert np.allclose(f(q, command), command, atol=1e-12)


def test_a_command_through_a_face_is_cut_to_the_barrier_and_least_squares():
    f = BarrierFilter(linear, LOW, HIGH, gamma=0.5)
    q = np.linalg.lstsq(M, np.array([0.9, 0.5, 0.5]), rcond=None)[0]
    command = q + np.linalg.lstsq(M, np.array([0.5, 0.0, 0.0]), rcond=None)[0]   # would end at x = 1.4
    out = f(q, command)
    # Linear kinematics: the projection is exact, h_x(t+1) = (1 - gamma) h_x(t) = 0.05 from the face.
    assert linear(out)[0] == pytest.approx(1.0 - 0.5 * 0.1, abs=1e-9)
    # Least squares: the change is along the face's gradient (M's first row) only.
    change = out - command
    row = M[0] / np.linalg.norm(M[0])
    assert np.allclose(change, row * (change @ row), atol=1e-9)


@pytest.mark.parametrize("kin, n, scale", [(linear, 5, 0.3), (planar, 3, 0.4)])
@pytest.mark.parametrize("gamma", [0.05, 0.5, 1.0])
def test_random_commands_never_cross_a_face(kin, n, scale, gamma):
    rng = np.random.default_rng(0)
    low, high = (0.1, 0.1, 0.1), (0.9, 0.9, 0.9)
    f = BarrierFilter(kin, low, high, gamma=gamma)
    q = (np.linalg.lstsq(M, np.array([0.5, 0.5, 0.5]), rcond=None)[0] if kin is linear
         else np.array([0.3, 1.2, 0.5]))
    assert h_min(kin(q), low, high) > 0
    for _ in range(200):
        command = q + rng.normal(0.0, scale, n)
        nxt = f(q, command)
        h_now, h_next = h_min(kin(q), low, high), h_min(kin(nxt), low, high)
        assert h_next >= -1e-9
        assert h_next >= (1 - gamma) * h_now - 1e-6
        q = nxt


def test_the_ends_of_gamma_give_different_steps():
    q = np.linalg.lstsq(M, np.array([0.9, 0.5, 0.5]), rcond=None)[0]
    command = q + np.linalg.lstsq(M, np.array([0.5, 0.0, 0.0]), rcond=None)[0]
    xs = [linear(BarrierFilter(linear, LOW, HIGH, gamma=g)(q, command))[0] for g in (0.01, 0.5, 1.0)]
    assert xs[0] < xs[1] < xs[2]
    assert xs[2] == pytest.approx(1.0, abs=1e-9)          # gamma = 1: the face itself is allowed


def test_outside_the_box_the_filter_pulls_back_in():
    f = BarrierFilter(linear, LOW, HIGH, gamma=0.5)
    q = np.linalg.lstsq(M, np.array([1.2, 0.5, 0.5]), rcond=None)[0]           # 0.2 outside the x face
    out = f(q, q)                                                                # the policy asks to hold
    assert linear(out)[0] == pytest.approx(1.1, abs=1e-9)                        # h goes -0.2 -> -0.1


@pytest.mark.parametrize("kwargs", [
    {"gamma": 0.0}, {"gamma": -0.1}, {"gamma": 1.5}, {"gamma": float("nan")},
    {"low": (0.0, 0.0), "high": (1.0, 1.0)},
    {"low": (0.0, 1.0, 0.0), "high": (1.0, 1.0, 1.0)},
    {"low": (0.0, 0.0, float("nan"))},
])
def test_malformed_settings_are_rejected(kwargs):
    args = {"low": LOW, "high": HIGH, "gamma": 0.5} | kwargs
    with pytest.raises(ValueError):
        BarrierFilter(linear, args["low"], args["high"], gamma=args["gamma"])


@pytest.mark.parametrize("q, command", [
    (np.zeros(5), np.zeros(4)),
    (np.zeros((5, 1)), np.zeros(5)),
    (np.zeros(5), np.array([0, 0, 0, 0, np.nan])),
    (np.array([0, 0, np.inf, 0, 0]), np.zeros(5)),
])
def test_malformed_joints_are_rejected(q, command):
    with pytest.raises(ValueError):
        BarrierFilter(linear, LOW, HIGH, gamma=0.5)(q, command)


def test_kinematics_that_do_not_return_a_3_vector_are_rejected():
    with pytest.raises(ValueError):
        BarrierFilter(lambda q: np.zeros(2), LOW, HIGH, gamma=0.5)(np.zeros(5), np.zeros(5))
