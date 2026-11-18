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
    log = load_log(make_session_log(_still, secs=5.0, keys={1.0: "5", 4.0: "6"}))
    start, end = marker_frames(log, "5")[0], marker_frames(log, "6")[0]
    wobble = np.where(np.arange(end - start) % 2 == 0, 0.001, -0.001)               # +1 mm, -1 mm, +1 mm ...
    log["ee"][start:end] = log["ee"][start:end].mean(axis=0) + np.stack([wobble, 0 * wobble, 0 * wobble], axis=1)
    log["ee"][:start] += 0.05                                                       # a lot of motion outside the segment
    assert abs(standing_jitter(log)["rms_mm"] - 1.0) < 1e-6


def test_standing_jitter_fails_loudly_without_both_markers(make_session_log):
    log = load_log(make_session_log(_still, secs=3.0, keys={1.0: "5"}))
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
from rll.teleop_quality import ruler_problems, ruler_scale  # noqa: E402


def _ruler_session(repeats=5):
    """Waypoints and keys of a ruler protocol: still 1 s at A (key 1), move to B in 0.5 s, still 1 s (key 2), back in 0.5 s."""
    way, keys, t = [(0.0, 0.4, 0.5)], {}, 0.0
    for (a, b), (k1, k2) in zip((((0.4, 0.5), (0.55, 0.5)), ((0.5, 0.6), (0.5, 0.4))), (("1", "2"), ("3", "4"))):   # right by 0.15 of the width; up by 0.2 of the height
        t += 2.0
        way.append((t, *a))                                                # 2 s to get into the block's start position
        for _ in range(repeats):
            way += [(t + 1.0, *a), (t + 1.5, *b), (t + 2.5, *b), (t + 3.0, *a)]
            keys[t + 0.95], keys[t + 2.45] = k1, k2
            t += 3.0
    way.append((t + 3.0, *a))
    keys[t + 0.1], keys[t + 2.9] = "5", "6"                                # the hand held still for 3 s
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


def test_a_repeat_whose_target_sat_on_the_workspace_limit_during_the_move_is_clipped_even_if_it_left_the_limit_by_the_end_marker(ruler_log):
    """Real session ruler-1: the target sat on the z ceiling for seconds and was 0.3 mm below it at the '2' marker, because
    the controller shifts its reference at the limit so the hand can come back at once. The arm travelled 4 cm, not 11."""
    from teleop_il.teleop import TeleopConfig
    threes, fours = marker_frames(ruler_log, "3"), marker_frames(ruler_log, "4")
    edited = {**ruler_log, "target": ruler_log["target"].copy()}
    edited["target"][threes[0] + 3:fours[0] - 3, 2] = TeleopConfig().high[2]             # the first up-down repeat, mid-move
    r = ruler_scale(edited)
    assert r["up_down"]["n"] == 4 and r["up_down"]["clipped"] == 1 and r["left_right"]["n"] == 5


def test_each_axis_has_its_own_marker_pair_so_one_dropped_marker_cannot_pair_across_blocks(ruler_log):
    r = ruler_scale(ruler_log)                                              # 1 and 2 are left-right, 3 and 4 are up-down
    assert r["left_right"]["n"] == 5 and r["up_down"]["n"] == 5
    mixed = {**ruler_log, "key": ruler_log["key"].copy()}
    mixed["key"][marker_frames(mixed, "3")[0]] = ""                          # an up-down start not pressed ...
    with pytest.raises(ValueError, match="alternate"):
        ruler_scale(mixed)                                                   # ... is an error in the 3/4 pair, never a shifted pairing


def test_a_pair_whose_arm_moved_along_the_other_axis_is_an_error_not_a_scale(ruler_log):
    swapped = {**ruler_log, "key": np.array([{"3": "1", "4": "2"}.get(str(k), str(k)) for k in ruler_log["key"]])}
    with pytest.raises(ValueError, match="moved"):
        ruler_scale(swapped)                                                 # the up-down moves were pressed as 1 and 2


def test_an_arm_that_moves_the_wrong_way_shows_as_a_negative_metres_per_image(ruler_log):
    flipped = {**ruler_log, "ee": ruler_log["ee"] * np.array([1.0, -1.0, 1.0])}
    assert np.mean(ruler_scale(flipped)["left_right"]["m_per_image"]) < -0.5


def _hand_lost(log, frames):
    lost = {**log, "filtered": log["filtered"].copy()}
    lost["filtered"][frames] = np.nan
    return lost


def test_one_lost_frame_at_a_marker_does_not_spoil_the_repeat(ruler_log):
    """Real session ruler-3, frame 1935: the hand was not seen in the frame of a '4' press."""
    lost = _hand_lost(ruler_log, marker_frames(ruler_log, "2")[0])
    m = ruler_scale(lost)["left_right"]["m_per_image"]
    assert np.all(np.isfinite(m)) and abs(np.mean(m) - 0.6) < 0.01


def test_a_hand_that_was_not_seen_at_some_markers_is_not_reported_as_an_arm_moving_against_the_hand(ruler_log):
    twos = marker_frames(ruler_log, "2")
    lost = _hand_lost(ruler_log, np.concatenate([np.arange(f - 6, f + 1) for f in twos[:2]]))      # two repeats: no picture at all
    r = ruler_scale(lost)
    assert np.isnan(r["left_right"]["m_per_image"]).sum() == 2
    assert not [p for p in ruler_problems(r) if "against" in p or "nan" in p]


def test_a_hand_never_seen_at_a_marker_is_reported_as_such(ruler_log):
    problems = ruler_problems(ruler_scale(_hand_lost(ruler_log, slice(None))))
    assert any("not seen" in p for p in problems) and not any("against" in p for p in problems)


# ---- seam 4: the command -----------------------------------------------------------------------------------------
import json  # noqa: E402

from rll.teleop_quality import main  # noqa: E402


def _save(tmp_path, log, name="edited.npz"):
    np.savez(tmp_path / name, **log)
    return tmp_path / name


def _run(tmp_path, path):
    code = main([str(path), "--runs-dir", str(tmp_path / "runs")])
    folders = sorted((tmp_path / "runs").iterdir())
    return code, folders, json.loads((folders[-1] / "result.json").read_text())


def test_a_good_ruler_session_passes_and_the_command_writes_a_new_folder_with_numbers_gates_and_null_checks(
        ruler_log, tmp_path, capsys):
    code, (folder,), result = _run(tmp_path, _save(tmp_path, ruler_log))
    assert code == 0 and folder.name.endswith("-teleop-quality") and result["passed"] is True and result["problems"] == []
    assert (folder / "table.txt").read_text() in capsys.readouterr().out
    assert result["command"][:6] == ["env", "-u", "PYTHONPATH", "uv", "run", "python"]
    assert set(result["gates"]) >= {"scale_band", "scale_spread_max", "repeats_min", "controller_median_mm_max", "lag_ms_max",
                                    "jitter_mm_max"}
    assert set(result) >= {"controller_error", "jitter", "lag_ms", "ruler", "replay", "log_sha256"}
    assert result["null_checks"] == {"shuffled_markers_fail_the_scale_gate": True}


def test_a_still_hand_with_markers_pressed_fails_the_scale_gate_and_shows_no_jitter(make_session_log, tmp_path):
    keys = {1.0 + 0.5 * i: ("1" if i % 2 == 0 else "2") for i in range(10)} | {7.0: "5", 10.0: "6"}
    path = make_session_log(_still, secs=11.0, keys=keys, name="still.npz")
    code, _, result = _run(tmp_path, path)
    assert code == 1 and result["passed"] is False
    assert result["jitter"]["rms_mm"] < 0.1                                   # a still hand leaves the arm still ...
    assert max(np.mean(result["ruler"][a]["scale"]) for a in ("left_right",)) < 0.05      # ... and that is not a ruler move


def test_a_log_without_markers_fails_loudly_but_still_reports_what_it_can(make_session_log, tmp_path):
    path = make_session_log(_sweep, secs=5.0, name="nomarkers.npz")
    code, _, result = _run(tmp_path, path)
    assert code == 1 and result["passed"] is False and any("marker" in p for p in result["problems"])
    assert result["controller_error"]["frames"] > 100


def test_a_replay_that_does_not_reproduce_the_logged_targets_fails(ruler_log, tmp_path):
    bad = {**ruler_log, "target": ruler_log["target"] + 0.001}
    code, _, result = _run(tmp_path, _save(tmp_path, bad))
    assert code == 1 and any("replay" in p for p in result["problems"])


def test_two_runs_make_two_folders(ruler_log, tmp_path):
    path = _save(tmp_path, ruler_log)
    main([str(path), "--runs-dir", str(tmp_path / "runs")])
    main([str(path), "--runs-dir", str(tmp_path / "runs")])
    assert len(list((tmp_path / "runs").iterdir())) == 2
