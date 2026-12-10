"""Film scored episodes of a policy with a normal full-resolution camera (S1/P1).

For each harness run folder (one task each) the lowest development seed the policy succeeded on and the lowest it failed on
are replayed through the harness's own closed loop (`rll.policy_harness.score_cell`): the policy sees its 96x128 policy camera,
the simulator states are kept, and the free camera of `rll.demo_video` films them afterwards. A clip's label is the
simulator's success flag in the replay; a replay that disagrees with the harness result prints DISAGREE and exits 1 (the clips
and manifests are still written, so `tools/check_videos.py` fails on them too). A manifest names one harness folder, so there
is one `manifest-<task>.json` per task.

env -u PYTHONPATH uv run python -m rll.policy_video --harness RUN_FOLDER [--harness RUN_FOLDER] --runs-dir runs
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from rll import demo_video
from rll import policy_harness as harness
from rll.demo_curve import BUILT_INS, DEV_SEEDS, Bad, read_harness
from rll.pipe_policy import PolicyServerError
from rll.run_folder import new_run_folder


def chosen_seeds(failed_seeds) -> tuple[int, int]:
    """(lowest successful seed, lowest failed seed): a fixed rule, so no episode is picked for how it looks."""
    failed = set(failed_seeds) & DEV_SEEDS
    succeeded = DEV_SEEDS - failed
    if not succeeded or not failed:
        raise Bad("the harness result needs at least one successful and one failed seed")
    return min(succeeded), min(failed)


class _StateRecorder:
    """An environment that also keeps the simulator state after the reset and after every control step."""

    def __init__(self, env) -> None:
        self.env, self.states = env, []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _keep(self) -> None:
        self.states.append((self.env.data.qpos.copy(), self.env.data.qvel.copy()))

    def reset(self, seed: int):
        obs = self.env.reset(seed)
        self.states = []
        self._keep()
        return obs

    def step(self, action):
        obs = self.env.step(action)
        self._keep()
        return obs


def _scored_cell(folder: Path) -> dict:
    _, cells = read_harness(folder)
    scored = [c for c in cells if c["policy"] not in BUILT_INS]
    if len(scored) != 1:
        raise Bad(f"{folder}: expected one scored policy cell, found {len(scored)}")
    return scored[0]


def _replay(folder: Path, cell: dict, policies_factory) -> list[dict]:
    """The two episodes of one harness cell, run closed loop with one policy server that is closed before returning."""
    task = cell["task"]
    env = _StateRecorder(harness.make_env(task, cell["scene"]))
    policies = policies_factory()
    episodes = []
    try:
        policy = policies.get(cell["policy"], task, env)
        for seed in chosen_seeds(cell["failed_seeds"]):
            result = harness.score_cell(policy, task, cell["paraphrase"], cell["scene"], (seed,), env=env)
            episodes.append({
                "seed": seed,
                "label": "success" if result.per_seed[0] else "failure",
                "harness_label": "failure" if seed in cell["failed_seeds"] else "success",
                "states": env.states,
                "target": env.target_xy if task == "place" else None,
                "model": env.model,
            })
    finally:
        policies.close()
    return episodes


def _film(folder: Path, name: str, episode: dict, camera, size) -> None:
    frames = demo_video.render_state_frames(episode["model"], camera, episode["states"], target=episode["target"], size=size)
    held = np.concatenate((frames, np.repeat(frames[-1:], demo_video.FPS, axis=0)))      # one still second at the end
    demo_video._encode_video(held, folder / name)


def _run(args, policies_factory) -> int:
    size = demo_video._size(args.size)
    lookat = demo_video._lookat(args.lookat)
    camera = demo_video._camera(args.azimuth, args.elevation, args.distance, lookat)
    inputs = [(Path(h).resolve(), _scored_cell(Path(h).resolve())) for h in args.harness]
    tasks = [cell["task"] for _, cell in inputs]
    if len(set(tasks)) != len(tasks):
        raise Bad("give at most one harness folder per task")
    for _, cell in inputs:
        chosen_seeds(cell["failed_seeds"])
    replays = [(source, cell, _replay(source, cell, policies_factory)) for source, cell in inputs]

    folder = new_run_folder(args.runs_dir, "policy-video")
    disagreements = 0
    for source, cell, episodes in replays:
        task, clips = cell["task"], []
        for episode in episodes:
            name = f"{task}_seed{episode['seed']}_{episode['label']}.mp4"
            _film(folder, name, episode, camera, size)
            steps = len(episode["states"]) - 1
            clips.append({"file": name, "policy": cell["policy"], "task": task, "seed": episode["seed"],
                          "label": episode["label"], "steps": steps})
            print(f"{task} seed={episode['seed']} label={episode['label']} harness={episode['harness_label']} "
                  f"steps={steps} clip={folder / name}")
            if episode["label"] != episode["harness_label"]:
                disagreements += 1
                print(f"DISAGREE: {task} seed {episode['seed']}: replay {episode['label']}, "
                      f"harness {episode['harness_label']}")
        with open(folder / f"manifest-{task}.json", "x") as file:
            json.dump({"harness": str(source), "command": args.command, "size": list(size), "fps": demo_video.FPS,
                       "camera": {"azimuth": args.azimuth, "elevation": args.elevation, "distance": args.distance,
                                  "lookat": list(lookat)},
                       "gl": mujoco.GLContext.__module__, "clips": clips}, file, indent=2)
    if disagreements:
        print(f"FAIL: {disagreements} replayed episode(s) disagree with the harness; clips are in {folder}")
        return 1
    print(f"PASS: {folder}")
    return 0


def main(argv=None, *, policies_factory=harness._Policies) -> int:
    parser = argparse.ArgumentParser(prog="rll.policy_video", description=__doc__)
    parser.add_argument("--harness", action="append", required=True, help="a policy-harness run folder, repeatable")
    parser.add_argument("--size", default="960x720")
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-25.0)
    parser.add_argument("--distance", type=float, default=0.8)
    parser.add_argument("--lookat", default="0.2,0,0.05")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)
    args.command = ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.policy_video",
                    *(argv if argv is not None else sys.argv[1:])]
    try:
        return _run(args, policies_factory)
    except (Bad, demo_video.DemoVideoError, harness.HarnessError, PolicyServerError, OSError, RuntimeError) as error:
        print(f"FAIL: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
