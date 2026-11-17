"""S2 and S3 for recovery copies: the cube is pushed, the path is re-anchored to where it settles, the copy is kept only
if the cube moved and then lifts, and no training row lies inside the disturbance."""
import numpy as np
import pytest
from teleop_il.dataset import read_dataset

from rll.condition_env import ConditionEnv
from rll.copies import MIN_DISPLACEMENT_M, PUSH_FINAL, SETTLED_FOR_STEPS, generate_recovery, label_rows
from rll.seeds import CONDITION_COPY_SEEDS, RECOVERY_COPY_SEEDS

DEMOS = "vendor/teleop-il/datasets/human_demos_100"
SEEDS = RECOVERY_COPY_SEEDS[:12]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("recovery") / "out"
    generate_recovery(DEMOS, out, seeds=SEEDS)
    return out


def test_the_final_push_is_the_strength_the_stress_suite_settled_on():
    assert PUSH_FINAL.name == "push" and PUSH_FINAL.push_speed == pytest.approx((0.675, 0.675))


def test_every_kept_recovery_copy_was_pushed_far_enough_and_lifts_when_replayed(made):
    ds = read_dataset(made)
    assert len(ds.episodes) >= 1
    for e in ds.episodes:
        env = ConditionEnv(PUSH_FINAL)
        env.reset(e.seed)
        for action in e.joint_targets:
            env.step(action)
            if env.success():
                break
        assert env.success()
        assert max(np.linalg.norm(p[:2] - e.cube_pose[0][:2]) for p in e.cube_pose) >= MIN_DISPLACEMENT_M


def test_the_manifest_names_the_push_and_where_the_cube_settled(made):
    ds = read_dataset(made)
    copies = ds.manifest["transform"]["copies"]
    for entry, e in zip(ds.manifest["episodes"], ds.episodes):
        d = copies[entry["file"]]["disturbance"]
        assert d["kind"] == "push" and 20 <= d["push_step"] <= 60        # the push window of the stress suite (A1)
        assert d["push_step"] < d["settled_step"] < e.steps


def test_label_rows_leave_out_the_rows_from_the_push_until_the_cube_settles():
    rows = label_rows(100, {"kind": "push", "push_step": 30, "settled_step": 41})
    assert list(rows) == list(range(0, 30)) + list(range(41, 100))
    assert list(label_rows(5, None)) == [0, 1, 2, 3, 4]


def test_a_seed_outside_the_recovery_block_is_refused(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        generate_recovery(DEMOS, tmp_path / "out", seeds=CONDITION_COPY_SEEDS[:1])


def test_the_command_with_recovery_writes_a_new_recovery_folder_and_reports_the_kept_count(tmp_path, capsys):
    from rll.copies import main
    assert main([DEMOS, "--recovery", "--runs-dir", str(tmp_path)], seeds=SEEDS[:3]) == 0
    (folder,) = tmp_path.iterdir()
    assert folder.name.endswith("-recovery-copies")
    counts = read_dataset(folder / "dataset").manifest["transform"]["counts"]
    assert counts["tried"] == 3 and "recovery copies" in capsys.readouterr().out


def test_a_copy_whose_cube_had_not_moved_far_at_the_settle_point_is_not_kept():
    """Seed 3002 on demo 2 lifts, but the push only moved the cube 0.x cm; later grasp movement must not count."""
    from teleop_il.controller import GripperController
    from rll.copies import make_recovery_copy
    demos = read_dataset(DEMOS).episodes
    assert make_recovery_copy(demos[2], 3002, ConditionEnv(PUSH_FINAL), GripperController()) is None


def test_the_recorded_displacement_is_the_one_at_the_settle_point(made):
    ds = read_dataset(made)
    for e, entry in zip(ds.episodes, ds.manifest["episodes"]):
        d = ds.manifest["transform"]["copies"][entry["file"]]["disturbance"]
        at_settle = np.linalg.norm(e.cube_pose[d["settled_step"] + SETTLED_FOR_STEPS - 1][:2] - e.cube_pose[0][:2])
        assert d["displacement_m"] == pytest.approx(at_settle) and at_settle >= MIN_DISPLACEMENT_M
