"""F1 seam 1: replaying a session log through Teleop and the simulator."""
import numpy as np
import pytest

from rll.teleop_quality import load_log, replay_session


def _sweep(t):                                          # hand still for 1 s, then right by 0.15 of the image in 2 s, then still
    return (0.5 + 0.15 * min(max((t - 1.0) / 2.0, 0.0), 1.0), 0.5)


def test_replaying_a_session_reproduces_the_targets_the_live_loop_commanded(make_session_log):
    log = load_log(make_session_log(_sweep, secs=5.0))
    replay = replay_session(log)
    live = log["engaged"].astype(bool) & log["detected"].astype(bool)
    assert live.sum() > 100
    np.testing.assert_allclose(replay.targets[live], log["target"][live], atol=1e-9)


def test_replaying_a_session_puts_the_gripper_where_the_live_simulator_had_it(make_session_log):
    log = load_log(make_session_log(_sweep, secs=5.0))
    replay = replay_session(log)
    live = log["engaged"].astype(bool) & log["detected"].astype(bool)
    assert np.abs(replay.ee[live] - log["ee"][live]).max() < 1e-6      # metres: with the fake clock the physics slices are the same, so it is exact


def test_replaying_a_session_with_several_attempts_resets_the_teleop_at_each_new_attempt(make_session_log):
    log = load_log(make_session_log(_sweep, secs=7.0, attempt_secs=2.0))
    assert len(set(log["attempt"].tolist())) >= 3
    replay = replay_session(log)
    live = log["engaged"].astype(bool) & log["detected"].astype(bool)
    np.testing.assert_allclose(replay.targets[live], log["target"][live], atol=1e-9)
    np.testing.assert_allclose(replay.ee[live], log["ee"][live], atol=1e-6)


# ---- seam 2: score_tracking: controller error, standing jitter, lag ---------------------------------------------------
from rll.teleop_quality import controller_error  # noqa: E402


def test_controller_error_is_the_commanded_target_against_the_simulator_gripper_per_axis(make_session_log):
    log = load_log(make_session_log(_sweep, secs=5.0))
    log["ee"] = log["target"] + np.array([0.004, -0.002, 0.001])      # a known miss of 4, 2 and 1 mm on every frame
    e = controller_error(log)
    np.testing.assert_allclose(e["median_abs_mm"], [4.0, 2.0, 1.0], atol=1e-9)
    assert abs(e["median_mm"] - 21 ** 0.5) < 1e-9 and e["frames"] > 100


def test_controller_error_ignores_frames_without_a_hand_without_the_clutch_and_under_the_assist(make_session_log):
    log = load_log(make_session_log(_sweep, secs=5.0))
    log["ee"] = log["target"] + np.array([0.004, 0.0, 0.0])
    clean = controller_error(log)
    n = len(log["t"])
    log["ee"][5:10] += 1.0                                              # a metre off, but the hand was not seen there
    log["detected"][5:10] = False
    log["ee"][20:25] += 1.0
    log["engaged"][20:25] = False                                       # clutch released
    log["ee"][40:45] += 1.0
    log["assist"] = np.where(np.arange(n) // 5 == 8, "active", log["assist"])     # the assist moved the arm, rows 40-44
    scored = controller_error(log)
    assert scored["frames"] == clean["frames"] - 15                     # the 15 frames above are left out ...
    np.testing.assert_allclose(scored["median_abs_mm"], clean["median_abs_mm"], atol=1e-9)     # ... and nothing else moves
    assert abs(scored["median_mm"] - clean["median_mm"]) < 1e-9 and abs(scored["p95_mm"] - clean["p95_mm"]) < 1e-9


from rll.teleop_quality import hand_arm_lag_ms, marker_frames, standing_jitter  # noqa: E402


def _still(t):
    return (0.5, 0.5)


def test_a_marker_key_is_found_by_the_frame_it_was_logged_in(make_session_log):
    log = load_log(make_session_log(_still, secs=3.0, keys={1.0: "3", 2.0: "4", 2.5: "3"}))
    threes, fours = marker_frames(log, "3"), marker_frames(log, "4")
    assert len(threes) == 2 and len(fours) == 1
    assert abs(log["t"][threes[0]] - 1.0) < 0.1 and abs(log["t"][fours[0]] - 2.0) < 0.1


def test_standing_jitter_is_the_rms_wobble_of_the_real_gripper_between_the_still_markers(make_session_log):
    log = load_log(make_session_log(_still, secs=5.0, keys={1.0: "3", 4.0: "4"}))
    start, end = marker_frames(log, "3")[0], marker_frames(log, "4")[0]
    wobble = np.where(np.arange(end - start) % 2 == 0, 0.001, -0.001)               # +1 mm, -1 mm, +1 mm ...
    log["ee"][start:end] = log["ee"][start:end].mean(axis=0) + np.stack([wobble, 0 * wobble, 0 * wobble], axis=1)
    log["ee"][:start] += 0.05                                                       # a lot of motion outside the segment
    assert abs(standing_jitter(log)["rms_mm"] - 1.0) < 1e-6


def test_standing_jitter_fails_loudly_without_both_markers(make_session_log):
    log = load_log(make_session_log(_still, secs=3.0, keys={1.0: "3"}))
    with pytest.raises(ValueError, match="marker"):
        standing_jitter(log)


def test_the_lag_is_how_long_the_arm_trails_the_hand(make_session_log):
    wave = lambda t: (0.5 + 0.1 * np.sin(2 * np.pi * t / 2.0), 0.5 + 0.05 * np.sin(2 * np.pi * t / 3.0))
    log = load_log(make_session_log(wave, secs=8.0))
    t = log["t"]
    log["ee"] = np.stack([0 * t, np.interp(t - 0.2, t, log["raw"][:, 0]), np.interp(t - 0.2, t, -log["raw"][:, 1])], axis=1)
    lag = hand_arm_lag_ms(log)
    assert abs(lag["left_right"] - 200) <= 20 and abs(lag["up_down"] - 200) <= 20


# ---- seam 3: ruler_scale -------------------------------------------------------------------------------------------
from rll.teleop_quality import ruler_scale  # noqa: E402


def _ruler_session(repeats=5):
    """Waypoints and keys of a ruler protocol: still 1 s at A (key 1), move to B in 0.5 s, still 1 s (key 2), back in 0.5 s."""
    way, keys, t = [(0.0, 0.4, 0.5)], {}, 0.0
    for a, b in (((0.4, 0.5), (0.55, 0.5)), ((0.5, 0.6), (0.5, 0.4))):     # right by 0.15 of the width; up by 0.2 of the height
        t += 2.0
        way.append((t, *a))                                                # 2 s to get into the block's start position
        for _ in range(repeats):
            way += [(t + 1.0, *a), (t + 1.5, *b), (t + 2.5, *b), (t + 3.0, *a)]
            keys[t + 0.95], keys[t + 2.45] = "1", "2"
            t += 3.0
    way.append((t + 3.0, *a))
    keys[t + 0.1], keys[t + 2.9] = "3", "4"                                # the hand held still for 3 s
    return way, keys, t + 3.0


def _hand_on(way):
    ts = [w[0] for w in way]
    return lambda t: (float(np.interp(t, ts, [w[1] for w in way])), float(np.interp(t, ts, [w[2] for w in way])))


@pytest.fixture(scope="module")
def ruler_log(make_session_log):
    way, keys, end = _ruler_session()
    return load_log(make_session_log(_hand_on(way), secs=end + 0.5, keys=keys, name="ruler.npz"))


def test_the_scale_is_arm_centimetres_per_ten_centimetres_of_hand_for_each_axis(ruler_log):
    r = ruler_scale(ruler_log)
    assert r["left_right"]["n"] == 5 and r["up_down"]["n"] == 5
    assert abs(np.mean(r["left_right"]["scale"]) - 0.9) < 0.01             # gain 0.6 m per image width x 0.15 = 9 cm for 10 cm
    assert abs(np.mean(r["up_down"]["scale"]) - 1.0) < 0.01                # gain 0.5 m per image height x 0.2 = 10 cm for 10 cm
    assert abs(np.mean(r["left_right"]["m_per_image"]) - 0.6) < 0.01 and abs(np.mean(r["up_down"]["m_per_image"]) - 0.5) < 0.01
    assert r["left_right"]["spread"] < 0.02 and r["up_down"]["spread"] < 0.02


def test_a_dropped_or_doubled_marker_fails_loudly_and_never_shifts_the_pairing(ruler_log):
    dropped = {**ruler_log, "key": ruler_log["key"].copy()}
    first_two = marker_frames(dropped, "2")[0]
    dropped["key"][first_two] = ""                                          # a '2' not pressed: 1, 1, 2, 1, 2 ...
    with pytest.raises(ValueError, match="alternate"):
        ruler_scale(dropped)


def test_a_repeat_whose_target_hit_the_workspace_limit_is_left_out_and_counted_as_clipped(ruler_log):
    from teleop_il.teleop import TeleopConfig
    clipped = {**ruler_log, "target": ruler_log["target"].copy()}
    clipped["target"][marker_frames(clipped, "2")[0], 2] = TeleopConfig().high[2]
    r = ruler_scale(clipped)
    assert r["left_right"]["n"] == 4 and r["left_right"]["clipped"] == 1 and r["up_down"]["n"] == 5


def test_an_arm_that_moves_the_wrong_way_shows_as_a_negative_metres_per_image(ruler_log):
    flipped = {**ruler_log, "ee": ruler_log["ee"] * np.array([1.0, -1.0, 1.0])}
    assert np.mean(ruler_scale(flipped)["left_right"]["m_per_image"]) < -0.5
