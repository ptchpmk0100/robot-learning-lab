import subprocess
import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from teleop_il.dataset import read_dataset
from teleop_il.env import CONTROL_DT
from teleop_il.ik import GRIPPER_CLOSED, GRIPPER_OPEN
from teleop_il.teleop import HandFrame, TeleopOutput

from rll.seeds import HUMAN_SORT_SEEDS, SORT_TUNE_SEEDS
from rll.sort_expert import SortArmController, grasp_point
from rll.sort_scene import CUBE_HALF, SORT_HOME, TRAYS, SortEnv


def test_seeded_layout_and_sentence_reveal_at_the_scheduled_step():
    from rll.sort_teleop import ScheduledSortEnv

    seed = HUMAN_SORT_SEEDS[0]
    reference = SortEnv().reset(seed)
    env = ScheduledSortEnv(sentence_step=2)
    obs = env.reset(seed)
    np.testing.assert_array_equal(obs["cube_pose"], reference["cube_pose"])
    assert obs["task"] == obs["target_tray"] == ""
    obs = env.step(SORT_HOME)
    assert obs["time"] == pytest.approx(CONTROL_DT)
    assert obs["task"] == obs["target_tray"] == ""
    obs = env.step(SORT_HOME)
    assert (obs["task"], obs["target_tray"]) == (reference["task"], reference["target_tray"])
    assert env.step(SORT_HOME)["task"] == reference["task"]
    assert env.reset(seed)["task"] == ""


@pytest.mark.parametrize("tray", TRAYS)
def test_ghost_reaches_each_tray_goal_through_hand_frames(tray):
    from rll.sort_teleop import SortTeleop

    env = SortEnv()
    env.reset(SORT_TUNE_SEEDS[0], tray=tray)
    teleop = SortTeleop()
    start = SortArmController().home_position
    goal = np.array([*TRAYS[tray].center_xy, 0.06])
    dx, dy, dz = goal - start
    for step in range(300):
        fraction = min(step / 120, 1)
        landmarks = np.full((21, 3), 0.5)
        landmarks[0, :2] += fraction * np.array([dy / 0.6, -dz / 0.5])
        out = teleop.update(HandFrame(step * CONTROL_DT, landmarks, None, True, forward_m=fraction * dx))
        assert out.joint_targets.shape == (6,)
        env.step(out.joint_targets)

    error_mm = 1_000 * np.linalg.norm(env.ee_position() - goal)
    print(f"{tray} ghost goal error {error_mm:.3f} mm")
    assert error_mm <= 20, f"{tray} ghost goal error {error_mm:.3f} mm"


def test_assist_closes_only_on_request_in_the_zone_and_preserves_arm_targets():
    from rll.sort_teleop import SortAssist

    assist = SortAssist()
    cube = np.array([0.24, -0.15, 0.02])
    near, far = grasp_point(cube), grasp_point(cube) + [0.08, 0.0, 0.0]
    open_action = TeleopOutput(np.array([*SORT_HOME[:5], GRIPPER_OPEN]), True, False, False)
    close_action = TeleopOutput(np.array([*SORT_HOME[:5], GRIPPER_CLOSED]), True, False, False)

    assert assist.update(open_action, ee=near, cube=cube).joint_targets[5] == GRIPPER_OPEN
    assert assist.update(close_action, ee=far, cube=cube).joint_targets[5] == GRIPPER_OPEN
    assert assist.fired == 0
    out = assist.update(close_action, ee=near, cube=cube)
    np.testing.assert_array_equal(out.joint_targets, close_action.joint_targets)
    assert out.info["assist"] == "active"
    assert assist.update(close_action, ee=far, cube=cube).joint_targets[5] == GRIPPER_CLOSED
    assert assist.fired == 1
    assert assist.update(open_action, ee=far, cube=cube).joint_targets[5] == GRIPPER_OPEN
    assist.reset()
    assert assist.fired == 0


@pytest.mark.parametrize("pinch_close", [False, True])
def test_record_pinch_requests_close_only_with_the_flag_and_assist_gates_it(tmp_path, monkeypatch, pinch_close):
    from rll import sort_teleop

    config = sort_teleop.SORT_TELEOP_CONFIG
    requests, outputs = [], []
    update_assist = sort_teleop.SortAssist.update

    def frames(env, steps):
        near = grasp_point(env.cube_position())
        far = near + [0.08, 0.0, 0.0]
        pinch_gap = config.pinch_close_below_m / 2
        release_gap = config.pinch_open_above_m * 2
        image = np.full((21, 3), 0.5)
        for step, (ee, gap) in enumerate(((far, pinch_gap), (near, pinch_gap), (near, release_gap))):
            monkeypatch.setattr(env, "ee_position", lambda ee=ee: ee)
            world = np.zeros((21, 3))
            world[8, 0] = gap
            yield HandFrame(step * CONTROL_DT, image, world, True)

    def track_request(self, out, **positions):
        requests.append(out.joint_targets[5])
        return update_assist(self, out, **positions)

    def collect_attempt(env, seed, attempt_outputs, source, drop_lost):
        outputs.extend(attempt_outputs)

    monkeypatch.setattr(sort_teleop, "_synthetic_frames", frames)
    monkeypatch.setattr(sort_teleop.SortAssist, "update", track_request)
    monkeypatch.setattr(sort_teleop, "_record_attempt", collect_attempt)
    args = ["record", "--attempt-secs", "1", "--tray", "left", "--dry-run", "--out", str(tmp_path), "--episodes", "1"]
    if pinch_close:
        args.append("--pinch-close")
    assert sort_teleop.main(args) == 0

    pinched = GRIPPER_CLOSED if pinch_close else GRIPPER_OPEN
    assert requests == [pinched, pinched, GRIPPER_OPEN]
    assert [out.joint_targets[5] for out in outputs] == [GRIPPER_OPEN, pinched, GRIPPER_OPEN]
    assert [out.info["assist"] for out in outputs] == ["off", "active" if pinch_close else "ready", "ready"]


def test_record_d5_command_dry_run_writes_a_readable_sort_dataset(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "rll.sort_teleop", "record", "--attempt-secs", "20", "--tray", "left", "--dry-run"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stderr
    (run,) = (tmp_path / "runs").iterdir()
    dataset = read_dataset(run / "dataset")
    assert dataset.episodes
    assert dataset.manifest["tray"] == "left"
    assert result.stdout.splitlines()[-1] == f"kept {len(dataset.episodes)} of 5"
    for entry, episode in zip(dataset.manifest["episodes"], dataset.episodes, strict=True):
        assert episode.seed in HUMAN_SORT_SEEDS
        assert episode.success
        assert episode.source == "synthetic+assist"
        assert episode.assist_fired > 0
        assert episode.assist_active.any()
        assert f"seed {episode.seed}: kept (assist used)" in result.stdout
        np.testing.assert_allclose(np.diff(episode.time), CONTROL_DT)
        with np.load(run / "dataset" / entry["file"], allow_pickle=False) as archive:
            assert set(archive.files) == {
                "time", "qpos", "qvel", "joint_targets", "cube_pose", "tracking_lost", "assist_active",
                "seed", "source", "success", "flagged", "assist_fired", "init_time", "init_qpos",
                "init_qvel", "init_ctrl", "init_qacc_warmstart", "init_hold_steps", "init_succeeded",
            }
        env = SortEnv()
        obs = env.reset(episode.seed)
        assert obs["target_tray"] == "left"
        env.restore({**episode.initial_state, "target_tray": "left"})
        for action in episode.joint_targets:
            env.step(action)
        assert env.success() and env.is_sorted()


@pytest.mark.parametrize("pinch_close", [False, True])
def test_live_attempts_use_hand_tracking_and_resume_on_fresh_seeds(tmp_path, monkeypatch, capsys, pinch_close):
    from teleop_il import live

    from rll import sort_teleop
    from rll.sort_teleop import main

    closed, shown = [], []
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    camera = SimpleNamespace(read=lambda: (True, image), close=lambda: closed.append("camera"))
    tracker = SimpleNamespace(detect=lambda frame, ms: SimpleNamespace(hand_landmarks=[]),
                              close=lambda: closed.append("tracker"))
    asked = {}
    monkeypatch.setattr(live, "Camera", lambda **kwargs: asked.update(kwargs) or camera)
    monkeypatch.setattr(live, "LatestFrameCamera", lambda camera: camera)
    monkeypatch.setattr(live, "HandTracker", lambda **kwargs: tracker)
    monkeypatch.setattr(live, "plain_letter_keys", lambda: None)
    monkeypatch.setattr(sort_teleop, "SortDisplay", lambda env: SimpleNamespace(
        compose=lambda frame, lines: shown.append(lines) or frame,
        close=lambda: closed.append("display"),
    ))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(
        waitKey=lambda ms: -1, imshow=lambda title, frame: None,
        destroyAllWindows=lambda: closed.append("window"),
    ))
    args = ["record", "--attempt-secs", "0.15", "--tray", "left", "--out", str(tmp_path), "--episodes", "1",
            "--camera-size", "1280x720", "--camera-device", "2"]
    if pinch_close:
        args.append("--pinch-close")
    assert main(args) == 0
    assert asked == {"device": 2, "width": 1280, "height": 720}
    assert main(args) == 0
    datasets = [read_dataset(run / "dataset") for run in tmp_path.iterdir()]
    assert len(datasets) == 2 and all(not data.episodes for data in datasets)
    assert len({data.manifest["attempted_seeds"][0] for data in datasets}) == 2
    assert shown and shown[0][0] == ""
    gripper_line = "Pinch thumb and index to close" if pinch_close else "Gripper open"
    assert all(gripper_line in lines for lines in shown)
    assert any("left tray" in lines[0].lower() for lines in shown)
    assert closed == ["window", "display", "camera", "tracker"] * 2
    assert capsys.readouterr().out.splitlines()[-1] == "kept 0 of 1"


def test_slow_webcam_frames_flag_tracking_loss_and_keep_simulator_cadence(monkeypatch):
    from teleop_il import live

    from rll import sort_teleop

    clock = SimpleNamespace(now=0.0)

    def wait_key(_):
        key = ord(" ") if clock.now == 0 else -1
        clock.now += 0.1
        return key

    def noop():
        pass

    landmark = SimpleNamespace(x=0.5, y=0.5, z=0.5)
    hand = [[landmark] * 21]
    monkeypatch.setattr(sort_teleop, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=lambda _: None))
    monkeypatch.setattr(live, "Camera", lambda **_: SimpleNamespace(
        read=lambda: (clock.now == 0, np.zeros((2, 2, 3), dtype=np.uint8)), close=noop))
    monkeypatch.setattr(live, "LatestFrameCamera", lambda camera: camera)
    monkeypatch.setattr(live, "HandTracker", lambda **_: SimpleNamespace(
        detect=lambda *_: SimpleNamespace(hand_landmarks=hand, hand_world_landmarks=hand), close=noop))
    monkeypatch.setattr(live, "plain_letter_keys", noop)
    monkeypatch.setattr(sort_teleop, "SortDisplay", lambda _: SimpleNamespace(compose=lambda *_: None, close=noop))
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(waitKey=wait_key, imshow=lambda *_: None,
                                                          destroyAllWindows=noop))

    env = sort_teleop.ScheduledSortEnv()
    seed = HUMAN_SORT_SEEDS[0]
    env.reset(seed)
    tray = TRAYS[env.target_tray]
    env.data.qpos[env._cube_qadr:env._cube_qadr + 3] = [*tray.center_xy, tray.floor_top + CUBE_HALF]
    mujoco.mj_forward(env.model, env.data)
    env._hold_needed = 6
    with sort_teleop._webcam_frames(env, attempt_secs=1) as (frames, _):
        recorded = list(frames(env, 6))
    assert len(recorded) == 6 and all(frame.image_landmarks is None for frame in recorded[1:])
    assert recorded[-1].t - recorded[0].t == pytest.approx(0.5)
    outputs = sort_teleop._teleop_outputs(env, sort_teleop.SortTeleop(), sort_teleop.SortAssist(), recorded)
    episode = sort_teleop._record_attempt(env, seed, outputs, "human")
    assert env.success() and env.is_sorted()
    assert episode is not None and episode.flagged and episode.tracking_lost[-1]
    np.testing.assert_allclose(episode.time, np.arange(6) * CONTROL_DT)


@pytest.mark.parametrize("contents", ["{", "[]", "{}", '{"attempted_seeds": [null]}',
                                      '{"attempted_seeds": [[4100]]}', '{"attempted_seeds": [9900]}'])
def test_record_rejects_malformed_prior_seed_manifest(tmp_path, capsys, contents):
    from rll.sort_teleop import main

    old_dataset = tmp_path / "existing-sort-teleop" / "dataset"
    old_dataset.mkdir(parents=True)
    manifest = old_dataset / "manifest.json"
    manifest.write_text(contents)
    args = ["record", "--attempt-secs", "20", "--tray", "left", "--out", str(tmp_path)]
    assert main(args) == 1
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("FAIL: ") and str(manifest) in err[0]
    assert list(tmp_path.iterdir()) == [old_dataset.parent]


def test_record_rejects_malformed_hand_tracking_model_before_opening_camera(tmp_path, monkeypatch, capsys):
    from teleop_il import live

    from rll.sort_teleop import main

    model = tmp_path / "invalid.task"
    model.write_bytes(b"malformed task file")
    monkeypatch.setattr(live, "MODEL_PATH", model)
    monkeypatch.setattr(live, "Camera", lambda: pytest.fail("camera must stay closed"))
    args = ["record", "--attempt-secs", "20", "--tray", "left", "--out", str(tmp_path / "runs")]
    assert main(args) == 1
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("FAIL: ") and str(model) in err[0]


def test_main_view_shows_the_cell_and_is_not_half_wall():
    import cv2
    import numpy as np

    from rll.sort_teleop import ScheduledSortEnv, SortDisplay

    env = ScheduledSortEnv()
    env.reset(4100)
    display = SortDisplay(env)
    try:
        image = display._render(display._main, "main", "off")
    finally:
        display.close()
    for name, part in (("top half", image[: image.shape[0] // 2]), ("bottom half", image[image.shape[0] // 2:])):
        counts = np.unique(part.reshape(-1, 3), axis=0, return_counts=True)[1]
        assert counts.max() / part.shape[0] / part.shape[1] < 0.6, f"{name} of the main view is mostly one flat colour"
    green = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), (50, 120, 80), (75, 255, 255))
    assert int((green > 0).sum()) > 100, "the green cube is not visible in the main view"


def _flag_every_output(monkeypatch):
    from dataclasses import replace

    from rll import sort_teleop

    original = sort_teleop.SortTeleop.update
    monkeypatch.setattr(sort_teleop.SortTeleop, "update", lambda self, frame: replace(original(self, frame), flagged=True))
    return sort_teleop


def test_an_attempt_where_the_hand_was_lost_is_dropped_only_when_asked(tmp_path, monkeypatch, capsys):
    sort_teleop = _flag_every_output(monkeypatch)
    code = sort_teleop.main(["record", "--attempt-secs", "20", "--tray", "left", "--dry-run", "--out", str(tmp_path),
                             "--episodes", "2", "--drop-lost-tracking"])
    out = capsys.readouterr().out
    assert code == 0
    (run,) = tmp_path.iterdir()
    assert read_dataset(run / "dataset").episodes == []
    assert "attempt dropped" in out
    assert out.splitlines()[-1] == "kept 0 of 2"


def test_by_default_a_lost_hand_attempt_is_kept_and_flagged(tmp_path, monkeypatch, capsys):
    sort_teleop = _flag_every_output(monkeypatch)
    code = sort_teleop.main(["record", "--attempt-secs", "20", "--tray", "left", "--dry-run", "--out", str(tmp_path),
                             "--episodes", "2"])
    capsys.readouterr()
    assert code == 0
    (run,) = tmp_path.iterdir()
    episodes = read_dataset(run / "dataset").episodes
    assert episodes and all(episode.flagged for episode in episodes)


@pytest.mark.parametrize("scale", ["0", "nan", "9"])
def test_a_gain_scale_outside_the_safe_range_fails_in_one_line(tmp_path, capsys, scale):
    from rll import sort_teleop

    code = sort_teleop.main(["record", "--attempt-secs", "5", "--tray", "left", "--dry-run", "--out", str(tmp_path),
                             "--gain-scale", scale])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == "" and len(captured.err.splitlines()) == 1 and captured.err.startswith("FAIL:")


def test_gain_scale_changes_how_far_the_arm_goes_for_the_same_hand_movement():
    from dataclasses import replace

    from rll.sort_teleop import SORT_TELEOP_CONFIG, SortTeleop

    def reach(scale):
        config = replace(SORT_TELEOP_CONFIG, gain_y=SORT_TELEOP_CONFIG.gain_y * scale)
        teleop = SortTeleop(config)
        out = None
        for step in range(60):
            landmarks = np.full((21, 3), 0.5)
            landmarks[:, 0] += 0.01 * min(step, 20)
            out = teleop.update(HandFrame(step * CONTROL_DT, landmarks, None, True))
        return out.info["target"][1]

    assert reach(1.5) != reach(1.0)


def test_ctrl_c_in_the_second_attempt_keeps_the_first_episode_and_reserves_both_seeds(tmp_path, monkeypatch):
    from rll import sort_teleop

    real, calls = sort_teleop._record_attempt, []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(sort_teleop, "_record_attempt", interrupted)
    with pytest.raises(KeyboardInterrupt):
        sort_teleop.main(["record", "--attempt-secs", "20", "--tray", "left", "--dry-run", "--out", str(tmp_path),
                          "--episodes", "3"])
    (run,) = tmp_path.iterdir()
    dataset = read_dataset(run / "dataset")
    assert len(dataset.manifest["attempted_seeds"]) == 2
    assert len(dataset.episodes) == len(dataset.manifest["episodes"]) <= 1


def test_a_failed_attempt_says_how_high_the_cube_got_and_how_far_from_the_tray(tmp_path, capsys):
    from rll import sort_teleop

    code = sort_teleop.main(["record", "--attempt-secs", "0.5", "--tray", "left", "--dry-run", "--out", str(tmp_path),
                             "--episodes", "1"])
    out = capsys.readouterr().out
    assert code == 0
    assert "not sorted after 10 steps: cube highest" in out
    assert "mm from the left tray centre" in out
    assert out.splitlines()[-1] == "kept 0 of 1"


@pytest.mark.parametrize("size", ["1280", "axb", "10x10", "1280x720x3", "99999x720"])
def test_a_bad_camera_size_fails_in_one_line(tmp_path, capsys, size):
    from rll import sort_teleop

    code = sort_teleop.main(["record", "--attempt-secs", "5", "--tray", "left", "--dry-run", "--out", str(tmp_path),
                             "--camera-size", size])
    captured = capsys.readouterr()
    assert code == 1 and captured.out == ""
    assert len(captured.err.splitlines()) == 1 and captured.err.startswith("FAIL:")


@pytest.mark.parametrize("options", [["--pinch-close=false"], ["--pinch-close", "--gain-scale", "bad"]])
def test_malformed_pinch_command_fails_in_one_line(tmp_path, capsys, options):
    from rll.sort_teleop import main

    args = ["record", "--attempt-secs", "5", "--tray", "left", "--dry-run", "--out", str(tmp_path)]
    assert main(args + options) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.splitlines()) == 1 and captured.err.startswith("FAIL:")
    assert not list(tmp_path.iterdir())
