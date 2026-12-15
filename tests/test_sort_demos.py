"""Sorting demonstration recorder contract."""
import hashlib
import json

import numpy as np
import pytest
from teleop_il.dataset import read_dataset

import rll.seeds as seed_blocks
from rll import sort_demos, sort_replay_check
from rll.seeds import NOISY_SORT_DEMO_SEEDS, SORT_DEMO_SEEDS
from rll.sort_demos import _record, main
from rll.sort_expert import SortExpert
from rll.sort_scene import TRAYS, SortEnv, sentence_for
from rll.task_sentences import check


class _Data:
    def __init__(self):
        self.time = 0.0
        self.qpos = np.zeros(13)
        self.qvel = np.zeros(12)


class FakeEnv:
    def __init__(self):
        self.data = _Data()
        self.good = False

    def reset(self, seed, tray=None):
        self.data.time = 0.0
        self.data.qpos[:] = seed
        self.good = seed % 2 == 0
        self.tray = tray
        self.pose = np.array([*TRAYS[tray].center_xy, 0.02, 1.0, 0.0, 0.0, 0.0])
        return {"cube_pose": self.pose.copy(),
                "target_tray": tray, "task": sentence_for(tray), "joint_pos": np.zeros(6)}

    def snapshot(self):
        return {"time": 0.0, "hold_steps": 0, "succeeded": False,
                "qpos": self.data.qpos.copy(), "qvel": self.data.qvel.copy(),
                "ctrl": np.zeros(6), "qacc_warmstart": np.zeros(12)}

    def step(self, action):
        self.data.time += 0.05
        self.data.qpos[:6] = action
        return {"cube_pose": self.pose.copy(),
                "target_tray": self.tray, "task": sentence_for(self.tray), "joint_pos": action}

    def success(self):
        return self.good and self.data.time >= 0.05


class FakeExpert:
    def reset(self):
        pass

    def __call__(self, obs):
        return np.full(6, obs["joint_pos"][0] + 1.0)


def test_records_only_successes_balanced_and_keeps_pre_action_rows(tmp_path):
    code = main(["--per-tray", "1", "--runs-dir", str(tmp_path)], seeds=range(9400, 9410),
                env_factory=FakeEnv, expert_factory=FakeExpert, max_steps=2)
    assert code == 0
    (folder,) = tmp_path.iterdir()
    data = read_dataset(folder / "dataset")
    assert len(data.episodes) == 3 and all(e.success for e in data.episodes)
    assert [e.seed for e in data.episodes] == [9400, 9402, 9404]
    assert all(np.all(e.qpos[0, :6] == e.seed) and np.all(e.joint_targets[0] == 1) for e in data.episodes)
    tasks = json.loads((folder / "tasks.json").read_text())
    assert [e["sentence"] for e in tasks["episodes"]] == [sentence_for(t) for t in TRAYS]
    for path in (folder / "dataset").glob("*.npz"):
        with np.load(path, allow_pickle=False) as archive:
            assert "task" not in archive.files and "target_tray" not in archive.files


def test_fails_loudly_when_successes_exhaust_the_seed_block(tmp_path, capsys):
    assert main(["--per-tray", "1", "--runs-dir", str(tmp_path)], seeds=(9401, 9403),
                env_factory=FakeEnv, expert_factory=FakeExpert, max_steps=1) == 1
    assert "FAIL" in capsys.readouterr().out


def test_explicit_open_loop_zero_noise_matches_legacy_arrays(tmp_path):
    args = ["--per-tray", "1"]
    default_runs, explicit_runs = tmp_path / "default", tmp_path / "explicit"
    assert main(args + ["--runs-dir", str(default_runs)], seeds=SORT_DEMO_SEEDS[:3]) == 0
    assert main(args + ["--runs-dir", str(explicit_runs), "--open-loop", "--noise-mm", "0"],
                seeds=SORT_DEMO_SEEDS[:3]) == 0
    (default_folder,) = default_runs.iterdir()
    (explicit_folder,) = explicit_runs.iterdir()
    # Pin the default recorder to the pre-change arrays, including the initial simulator state.
    legacy = {
        9400: "7f28c9c5b56a2fd465fcd9fd1c12f4851e509d8c03a7437c564a93ff6d573aa1",
        9401: "6f9954d4d1169bd85ee35e8d581eb4047c2e9ee4acf4d92ce190f12a93590907",
    }
    checked = set()
    for path in (default_folder / "dataset").glob("*.npz"):
        with (np.load(path, allow_pickle=False) as original,
              np.load(explicit_folder / "dataset" / path.name, allow_pickle=False) as explicit):
            seed = int(original["seed"])
            if seed not in legacy:
                continue
            assert sorted(original.files) == sorted(explicit.files)
            data = b"".join(original[key].tobytes() for key in sorted(original.files))
            assert hashlib.sha256(data).hexdigest() == legacy[seed]
            for key in original.files:
                assert original[key].dtype == explicit[key].dtype
                assert original[key].shape == explicit[key].shape
                assert original[key].tobytes() == explicit[key].tobytes(), key
            checked.add(seed)
    assert checked == set(legacy)


def test_noisy_block_is_disjoint_and_requires_explicit_selection(tmp_path, capsys):
    assert NOISY_SORT_DEMO_SEEDS == tuple(range(5100, 5400))
    for name, block in vars(seed_blocks).items():
        if name != "NOISY_SORT_DEMO_SEEDS" and isinstance(block, tuple):
            assert set(NOISY_SORT_DEMO_SEEDS).isdisjoint(block), name
    assert set(NOISY_SORT_DEMO_SEEDS).isdisjoint(range(1000, 2000))
    assert set(NOISY_SORT_DEMO_SEEDS).isdisjoint(range(10000, 10100))
    assert set(NOISY_SORT_DEMO_SEEDS).isdisjoint(range(20000, 20100))
    args = ["--per-tray", "1", "--runs-dir", str(tmp_path)]
    seeds = NOISY_SORT_DEMO_SEEDS[:6]
    assert main(args, seeds=seeds, env_factory=FakeEnv, expert_factory=FakeExpert) == 1
    assert capsys.readouterr().err.splitlines() == ["FAIL: demonstrations are recorded only on SORT_DEMO_SEEDS"]
    assert main(args + ["--seeds", "noisy"], env_factory=FakeEnv, expert_factory=FakeExpert) == 0
    (folder,) = tmp_path.iterdir()
    assert [ep.seed for ep in read_dataset(folder / "dataset").episodes] == list(seeds[::2])


def test_noisy_recording_is_reproducible_and_labels_are_clean():
    env = SortEnv()
    seed = NOISY_SORT_DEMO_SEEDS[0]
    expert = SortExpert(closed_loop=True)
    noisy = _record(env, expert, seed, "middle", 8, 5)
    repeated = _record(env, expert, seed, "middle", 8, 5)
    noiseless = _record(env, expert, seed, "middle", 8)
    np.testing.assert_array_equal(noisy.qpos, repeated.qpos)
    np.testing.assert_array_equal(noisy.joint_targets, repeated.joint_targets)
    assert not np.array_equal(noisy.qpos[1:], noiseless.qpos[1:])
    expert.reset()
    expected = [expert({"joint_pos": qpos[:6], "cube_pose": cube, "target_tray": "middle"})
                for qpos, cube in zip(noisy.qpos, noisy.cube_pose)]
    np.testing.assert_array_equal(noisy.joint_targets, expected)


def test_two_noisy_demonstrations_replay_the_executed_targets(tmp_path, monkeypatch, capsys):
    class ObservedEnv(SortEnv):
        def reset(self, seed, *, tray=None):
            executed[seed] = []
            self.seed = seed
            return super().reset(seed, tray=tray)

        def step(self, action):
            executed[self.seed].append(np.asarray(action).copy())
            return super().step(action)

    executed = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sort_demos, "TRAYS", ("left", "middle"))
    seeds = NOISY_SORT_DEMO_SEEDS[:2]
    assert main(["--per-tray", "1", "--seeds", "noisy", "--noise-mm", "5"],
                seeds=seeds, env_factory=ObservedEnv) == 0
    (run,) = (tmp_path / "runs").glob("*-sort-demos")
    dataset = run / "dataset"
    capsys.readouterr()
    assert sort_replay_check.main([str(dataset), "--min-fraction", "1"]) == 0
    assert "replayed 2 of 2" in capsys.readouterr().out
    data = read_dataset(dataset)
    for row, episode in zip(data.manifest["episodes"], data.episodes, strict=True):
        with np.load(dataset / row["file"], allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["executed_targets"], executed[episode.seed])
            assert not np.array_equal(archive["executed_targets"], episode.joint_targets)


def test_noisy_recording_uses_spare_seeds_after_a_failed_attempt(tmp_path, monkeypatch):
    class OneFailedAttempt(FakeEnv):
        def reset(self, seed, tray=None):
            obs = super().reset(seed, tray)
            self.good = seed != 5111
            return obs

    monkeypatch.setattr(sort_demos, "NOISY_SORT_DEMO_SEEDS", (5100, 5111, 5399))
    assert main(["--per-tray", "1", "--seeds", "noisy", "--runs-dir", str(tmp_path)],
                env_factory=OneFailedAttempt, expert_factory=FakeExpert, max_steps=1) == 0
    (folder,) = tmp_path.iterdir()
    report = json.loads((folder / "run.json").read_text())
    assert report["seeds"] == [5100, 5399, 5400]


def test_reactive_flag_combines_with_closed_loop(tmp_path, monkeypatch):
    def make_expert(*, closed_loop, reactive):
        assert closed_loop and reactive
        return FakeExpert()

    monkeypatch.setattr("rll.sort_demos.SortExpert", make_expert)
    args = ["--per-tray", "1", "--runs-dir", str(tmp_path), "--reactive", "--closed-loop"]
    assert main(args, seeds=SORT_DEMO_SEEDS[:6], env_factory=FakeEnv) == 0


@pytest.mark.parametrize(("args", "message"), [
    (["--noise-mm", "nan"], "--noise-mm must be finite and nonnegative"),
    (["--reactive=true"], "argument --reactive: ignored explicit argument 'true'"),
])
def test_malformed_argument_returns_one_fail_line(capsys, args, message):
    assert main(["--per-tray", "1", *args]) == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.splitlines() == [f"FAIL: {message}"]


def test_malformed_task_file_returns_one_fail_line(tmp_path, capsys):
    path = tmp_path / "tasks.json"
    path.write_text("{")
    assert check(path) == 1
    output = capsys.readouterr()
    assert output.err == ""
    (line,) = output.out.splitlines()
    assert line.startswith(f"FAIL: cannot read {path}:")


class _LateSuccessEnv(FakeEnv):
    """Succeeds after four steps, so a gripper pattern of four steps is recorded."""

    def success(self):
        return self.good and self.data.time >= 0.2 - 1e-9


class _GripperPatternExpert:
    """Seeds in RETRY_SEEDS open-close-open-close (two closes); every other seed opens then closes once."""

    RETRY_SEEDS = frozenset({9402, 9406})

    def __init__(self):
        self._step = 0

    def reset(self):
        self._step = 0

    def __call__(self, obs):
        seed = round(obs["joint_pos"][0])
        pattern = [1, 0, 1, 0] if seed in self.RETRY_SEEDS else [1, 0, 0, 0]
        action = np.zeros(6)
        action[5] = pattern[min(self._step, 3)]
        action[0] = seed
        self._step += 1
        return action


class _SeedEnv(_LateSuccessEnv):
    def reset(self, seed, tray=None):
        obs = super().reset(seed, tray)
        obs["joint_pos"] = np.full(6, float(seed))
        return obs


def _first_try_run(tmp_path, seeds, per_tray=1):
    return main(["--per-tray", str(per_tray), "--runs-dir", str(tmp_path), "--first-try"], seeds=seeds,
                env_factory=_SeedEnv, expert_factory=_GripperPatternExpert, max_steps=4)


def test_first_try_drops_retry_episodes_and_counts_them(tmp_path):
    # even seeds succeed; 9402 and 9406 are retries and must be dropped, odd seeds fail
    assert _first_try_run(tmp_path, range(9400, 9412)) == 0
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "run.json").read_text())
    assert result["seeds"] == [9400, 9404, 9408]
    assert result["first_try"] is True
    assert (result["tried"], result["kept"], result["dropped_failed"], result["dropped_retry"]) == (9, 3, 4, 2)
    assert result["tried"] == result["kept"] + result["dropped_failed"] + result["dropped_retry"]


def test_without_first_try_flag_retries_are_kept(tmp_path):
    assert main(["--per-tray", "1", "--runs-dir", str(tmp_path)], seeds=range(9400, 9412),
                env_factory=_SeedEnv, expert_factory=_GripperPatternExpert, max_steps=4) == 0
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "run.json").read_text())
    assert result["seeds"] == [9400, 9402, 9404] and result["first_try"] is False


def test_first_try_exhaustion_writes_counts_and_fails(tmp_path, capsys):
    assert _first_try_run(tmp_path, (9402, 9406, 9400, 9401)) == 1
    out = capsys.readouterr().out
    assert out.count("FAIL") == 1 and "tried 4" in out and "kept 1" in out
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "run.json").read_text())
    assert result["passed"] is False
    assert (result["tried"], result["kept"], result["dropped_failed"], result["dropped_retry"]) == (4, 1, 1, 2)
    assert not (folder / "dataset").exists()


def _short_last_tray_run(tmp_path, monkeypatch, min_total, min_per_tray):
    monkeypatch.setattr(sort_demos, "FIRST_TRY_MIN_TOTAL", min_total)
    monkeypatch.setattr(sort_demos, "FIRST_TRY_MIN_PER_TRAY", min_per_tray)
    # even seeds succeed: left gets 9400 and 9404, middle 9408 and 9410, right only 9412 before the seeds run out
    return _first_try_run(tmp_path, (9400, 9404, 9408, 9410, 9412), per_tray=2)


def test_first_try_exhaustion_above_the_floors_still_writes_the_dataset(tmp_path, monkeypatch):
    assert _short_last_tray_run(tmp_path, monkeypatch, 5, 1) == 0
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "run.json").read_text())
    assert result["passed"] is True and result["exhausted"] is True
    assert result["kept_per_tray"] == {"left": 2, "middle": 2, "right": 1}
    assert result["seeds"] == [9400, 9404, 9408, 9410, 9412]
    assert len(read_dataset(folder / "dataset").episodes) == 5 and (folder / "tasks.json").is_file()


@pytest.mark.parametrize(("min_total", "min_per_tray"), [(6, 1), (5, 2)])
def test_first_try_exhaustion_below_a_floor_fails_and_writes_only_the_counts(tmp_path, monkeypatch, capsys,
                                                                             min_total, min_per_tray):
    assert _short_last_tray_run(tmp_path, monkeypatch, min_total, min_per_tray) == 1
    assert capsys.readouterr().out.count("FAIL") == 1
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "run.json").read_text())
    assert result["passed"] is False and result["kept_per_tray"] == {"left": 2, "middle": 2, "right": 1}
    assert not (folder / "dataset").exists()


def test_success_run_json_reports_kept_per_tray(tmp_path):
    assert _first_try_run(tmp_path, range(9400, 9412)) == 0
    (folder,) = tmp_path.iterdir()
    result = json.loads((folder / "run.json").read_text())
    assert result["kept_per_tray"] == {"left": 1, "middle": 1, "right": 1} and result["exhausted"] is False


def test_close_events_matches_demo_retries_script():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("demo_retries", Path(__file__).parents[1] / "scripts" / "demo_retries.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for pattern in ([1, 0, 1, 0], [1, 0, 0, 0], [1, 1, 1], [0, 0], [0, 1, 0, 1, 0]):
        assert sort_demos.close_events(pattern) == module.close_events(pattern), pattern


def test_lownoise_block_selected_by_name_and_rejects_foreign_seeds(tmp_path, capsys):
    assert main(["--per-tray", "1", "--runs-dir", str(tmp_path), "--seeds", "lownoise"], seeds=(9400,),
                env_factory=FakeEnv, expert_factory=FakeExpert) == 1
    err = capsys.readouterr().err
    assert err.splitlines() == ["FAIL: demonstrations are recorded only on LOWNOISE_SORT_DEMO_SEEDS"]
    assert main(["--per-tray", "1", "--runs-dir", str(tmp_path), "--seeds", "lownoise"],
                seeds=range(5600, 5610), env_factory=FakeEnv, expert_factory=FakeExpert, max_steps=2) == 0
    (folder,) = tmp_path.iterdir()
    assert json.loads((folder / "run.json").read_text())["seed_block"] == "LOWNOISE_SORT_DEMO_SEEDS"



class _ThreeValuedGripperExpert(_GripperPatternExpert):
    def __call__(self, obs):
        action = super().__call__(obs)
        action[5] = [1, 0.5, 0, 1][min(self._step - 1, 3)]
        return action


def test_first_try_fails_with_one_line_on_a_three_valued_gripper_target(tmp_path, capsys):
    code = main(["--per-tray", "1", "--runs-dir", str(tmp_path), "--first-try"], seeds=range(9400, 9412),
                env_factory=_SeedEnv, expert_factory=_ThreeValuedGripperExpert, max_steps=4)
    assert code == 1
    output = capsys.readouterr()
    assert output.err == ""
    (line,) = output.out.splitlines()
    assert line.startswith("FAIL: seed 9400: the gripper target has 3 different values")
    assert not any(tmp_path.iterdir())


def test_close_events_rejects_more_than_two_values():
    with pytest.raises(ValueError, match="3 different values"):
        sort_demos.close_events([1, 0.5, 0, 1])
