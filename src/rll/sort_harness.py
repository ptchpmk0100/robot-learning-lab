"""`python -m rll.sort_harness score --policy NAME`: closed-loop scoring of camera policies on the sorting task
(`rll.sort_scene`). Each tray is forced in turn on the same seeds (`--tray NAME` scores one). A camera policy is shown the six
joint positions, the sentence and the front and wrist images, never the cube pose. Success is `env.success()`; the 3x3 table
(tray asked, tray the cube ended in, or none) is read from the cube's pose in the simulator when the episode ends, so its
diagonal can exceed the successes (a cube still moving or still held is in a tray but not sorted).

Policies: `do-nothing`, `random`, `expert` (scripted, reads the simulator state: a reference row), `lerobot:CHECKPOINT_DIR`,
`lerobot-cuda:CHECKPOINT_DIR` (ACT or SmolVLA, served with `--cameras front,wrist`; a checkpoint must be fed both cameras unless
`--one-camera front` declares a front-only one such as run H's VQ-BeT: then exactly that camera, stored as `one_camera` in result.json)
and `pipe:COMMAND`. Seeds: `--seeds dev`
(60000-60099, default), `tune` (9900-9999), `held-out` (70000-70099, needs `--checkpoint LABEL`) or `video` (80000-80019, the clips
of the sorting video: scored with its null checks but a diagnosis that cannot pass and exits 1, which `check` refuses; `--video` takes at
most 10 seeds of it per call, so 20 clips need two calls). `--trial N` runs the
first N seeds of dev or tune to try things out: the result says so, cannot pass and the command exits 1. Do-nothing and
random null checks run per tray on the same seeds. Writes a new folder under runs/ (result.json, table.txt, and for
`--seeds list:S1,S2,...` replays sorting demonstration seeds (9400-9899) on the one tray named by `--tray`, for the memorize test:
a diagnosis that says so, cannot pass and exits 1, like `--trial`. `--video SEED` videos.json and front-beside-wrist clips).
`--trace-out PATH` saves per-step phase traces and their result digest inside the new run folder.

`python -m rll.sort_harness check RESULT.json` exits 0 only if a result file is a passing score that agrees with itself and
with the seed blocks, episode length, tray sentences and null limits of the code. It does not re-run episodes, so the per-episode outcomes,
the latencies and the checkpoint label are not verified against anything outside the file."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from teleop_il.evaluation import HoldPolicy, RandomPolicy, wilson_interval

from rll import policy_harness as h
from rll.gate import null_verdict
from rll.pipe_policy import PipePolicy, PolicyServerError
from rll.run_folder import new_run_folder
from rll.seeds import (
    SORT_DEMO_SEEDS,
    SORT_DEV_SEEDS,
    SORT_HELD_OUT_SEEDS,
    SORT_TUNE_SEEDS,
    VIDEO_SORT_SEEDS,
)
from rll.sort_expert import SortExpert
from rll.sort_scene import (
    _WALL_HALF_THICKNESS,
    CAMERAS,
    CUBE_HALF,
    EPISODE_STEPS,
    TARGET_OBJECT,
    TRAYS,
    SortEnv,
    sentence_for,
)

SEED_BLOCKS = {"dev": SORT_DEV_SEEDS, "tune": SORT_TUNE_SEEDS, "held-out": SORT_HELD_OUT_SEEDS, "video": VIDEO_SORT_SEEDS}
DIAGNOSIS_BLOCK = "video"   # scored for its clips only: cannot pass, `check` refuses it
ENDS = (*TRAYS, "none")
SERVED_ENV = ("LEROBOT_FP32_EXPERT",)   # environment variables that change what the policy server loads; recorded in result.json


def _cube_bottom(pose) -> float:
    w, x, y, z = pose[3:]
    up = np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])     # third row of the rotation
    return float(pose[2] - CUBE_HALF * np.abs(up).sum())


def _inside_tray(pose, tray) -> bool:
    inner = np.array(tray.half_xy) - _WALL_HALF_THICKNESS
    return bool(np.all(np.abs(pose[:2] - tray.center_xy) <= inner))


def tray_of(env) -> str:
    """The tray the cube is in now: its centre inside the walls and its lowest point below their top; else "none"."""
    pose = env.object_pose(TARGET_OBJECT)
    bottom = _cube_bottom(pose)
    for name, tray in TRAYS.items():
        if _inside_tray(pose, tray) and bottom < tray.wall_height:
            return name
    return "none"


def _trace_row(env, step: int, tray: str, action, obs) -> dict:
    pose = env.object_pose(TARGET_OBJECT)
    touching = set()
    for contact in env.data.contact[:env.data.ncon]:
        pair = {int(contact.geom1), int(contact.geom2)}
        if env._cube_geom in pair:
            for geom in pair - {env._cube_geom}:
                touching.add(env.model.body(int(env.model.geom_bodyid[geom])).name)
    return {"step": step, "ee_cube": float(np.linalg.norm(env.ee_position() - pose[:3])),
            "bottom": _cube_bottom(pose), "grasp": {"gripper", "moving_jaw_so101_v1"} <= touching,
            "in_tray": _inside_tray(pose, TRAYS[tray]),
            "gripper_cmd": float(np.asarray(action, float)[-1]), "gripper_pos": float(np.asarray(obs["joint_pos"], float)[-1])}


def run_episode(env, policy, seed: int, tray: str, *, privileged: bool = False, max_steps: int = EPISODE_STEPS,
                record: list | None = None, trace: list | None = None) -> tuple[bool, str, list[float]]:
    """(success, tray the cube ended in, milliseconds of each policy call). `privileged` is for the scripted expert only: it
    is given the simulator's observation; every other policy gets joints, sentence and (if it asks) the camera images."""
    obs = env.reset(seed, tray=tray)
    if isinstance(policy, PipePolicy):
        policy.reset(seed)
    elif hasattr(policy, "reset"):
        policy.reset()
    wants_images = bool(getattr(policy, "needs_image", False))
    call_ms = []
    for step in range(max_steps):
        view = dict(obs) if privileged else {"joint_pos": obs["joint_pos"]}
        view["sentence"] = env.task
        if wants_images or record is not None:
            images = {camera: env.render(camera) for camera in CAMERAS}
            if wants_images:
                view["images"] = images
            if record is not None:
                record.append(np.hstack(list(images.values())))
        started = time.perf_counter()
        action = policy(view)
        call_ms.append((time.perf_counter() - started) * 1000.0)
        obs = env.step(action)
        if trace is not None:
            trace.append(_trace_row(env, step, tray, action, obs))
        if env.success():
            break
    if record is not None:
        record.append(np.hstack([env.render(camera) for camera in CAMERAS]))
    return bool(env.success()), tray_of(env), call_ms


def server_command(kind: str, rest: str, execution: dict) -> list[str]:
    command = h._server_command(kind, rest, **execution)
    return command if kind == "pipe" else [*command, "--cameras", ",".join(CAMERAS)]


def _plan(args, seed_blocks) -> dict:
    """Everything that can be refused is refused here, before a policy starts or a folder is made."""
    h.parse_policy(args.policy)
    if args.tray is not None and args.tray not in TRAYS:
        raise h.HarnessError(f"no tray named {args.tray!r}; choose from {', '.join(TRAYS)}")
    if args.seeds.startswith(h.SEED_LIST):
        return _plan_listed(args)
    if args.seeds not in seed_blocks:
        raise h.HarnessError(f"unknown seed block {args.seeds!r}; choose from {', '.join(seed_blocks)}")
    seeds = tuple(int(x) for x in seed_blocks[args.seeds])
    if args.seeds == "held-out":
        if not (args.checkpoint or "").strip():
            raise h.HarnessError("held-out seeds need --checkpoint LABEL: they are scored once per chosen configuration")
        if args.trial is not None:
            raise h.HarnessError("--trial cannot use held-out seeds: try things on dev or tune")
    if args.trial is not None:
        if not 1 <= args.trial <= len(seeds):
            raise h.HarnessError(f"--trial must be between 1 and {len(seeds)}")
        seeds = seeds[:args.trial]
    return {"seeds": seeds, "trays": [args.tray] if args.tray else list(TRAYS),
            "video": h.parse_video_seeds(args.video, seeds),
            "execution": h.execution_options(args.n_action_steps, args.temporal_ensemble, [args.policy]) or {}}


def _plan_listed(args) -> dict:
    """`--seeds list:S1,S2,...`: replay chosen demonstration seeds on one named tray, to diagnose a policy (the memorize test)."""
    if args.tray is None:
        raise h.HarnessError("--seeds list: needs --tray: each demonstration belongs to one tray; replay one tray's seeds at a time")
    if args.trial is not None:
        raise h.HarnessError("--trial does nothing with --seeds list:; name the seeds you want")
    seeds = h.parse_seed_list(args.seeds)
    outside = [x for x in seeds if x not in SORT_DEMO_SEEDS]
    if outside:
        raise h.HarnessError(f"--seeds list: takes sorting demonstration seeds ({SORT_DEMO_SEEDS[0]} to {SORT_DEMO_SEEDS[-1]}) only, "
                             f"got {outside[0]}")
    return {"seeds": seeds, "trays": [args.tray], "video": h.parse_video_seeds(args.video, seeds),
            "execution": h.execution_options(args.n_action_steps, args.temporal_ensemble, [args.policy]) or {}}


def _null_checks(env, plan, max_steps) -> tuple[dict, list[str]]:
    checks, problems = {}, []
    for tray in plan["trays"]:
        counts = [sum(run_episode(env, policy, seed, tray, max_steps=max_steps)[0] for seed in plan["seeds"])
                  for policy in (HoldPolicy(), RandomPolicy(*env.action_bounds, seed=0))]
        checks[tray] = {"n": len(plan["seeds"]), "do_nothing": counts[0], "random": counts[1]}
        problems += [f"{tray}: {p}" for p in null_verdict(len(plan["seeds"]), *counts)]
    return checks, problems


CHECKPOINT_KINDS = ("lerobot", "lerobot-cuda")


def _need_both_cameras(camera_map) -> None:
    fed = set(camera_map.values()) if isinstance(camera_map, dict) else set()
    _need(fed == set(CAMERAS), f"the checkpoint must be fed the cameras {', '.join(CAMERAS)}; it was fed {sorted(fed) or 'none'}")


def _need_cameras(camera_map, one_camera: str | None) -> None:
    """Both cameras, unless the score was declared one-camera: then exactly that camera and no other."""
    if one_camera is None:
        _need_both_cameras(camera_map)
        return
    fed = set(camera_map.values()) if isinstance(camera_map, dict) else set()
    _need(fed == {one_camera}, f"the checkpoint must be fed only the camera {one_camera}; it was fed {sorted(fed) or 'none'}")


def _score(env, spec: str, plan: dict, staging: Path, max_steps: int, traces: list | None = None,
           one_camera: str | None = None):
    kind, rest = h.parse_policy(spec)
    if kind == "do-nothing":
        policy = HoldPolicy()
    elif kind == "random":
        policy = RandomPolicy(*env.action_bounds, seed=0)
    elif kind == "expert":
        policy = SortExpert()
    else:
        policy = PipePolicy(server_command(kind, rest, plan["execution"]))
    rows, clips, camera_map = [], [], None
    try:
        if isinstance(policy, PipePolicy):
            policy.reset(plan["seeds"][0])          # the reply to a reset names the cameras the server feeds
            camera_map = policy.last_reply.get("cameras")
            if kind in CHECKPOINT_KINDS:
                _need_cameras(camera_map, one_camera)  # before any episode; a one-camera score only if declared
        for tray in plan["trays"]:
            episodes, call_ms = [], []
            for seed in plan["seeds"]:
                frames = [] if seed in plan["video"] else None
                trace = [] if traces is not None else None
                ok, ended, ms = run_episode(env, policy, seed, tray, privileged=kind == "expert", max_steps=max_steps,
                                            record=frames, trace=trace)
                episodes.append({"seed": seed, "success": ok, "ended": ended})
                if traces is not None:
                    traces.append({"tray": tray, "seed": seed, "success": ok, "rows": trace})
                call_ms += ms
                if frames is not None:
                    name = f"{tray}_seed{seed}.mp4"
                    h._encode_video(frames, staging / name, scale=1)
                    clips.append({"file": f"videos/{name}", "tray": tray, "seed": seed,
                                  "label": "success" if ok else "failure", "ended": ended, "frames": len(frames)})
            successes = sum(e["success"] for e in episodes)
            rows.append({"tray": tray, "sentence": sentence_for(tray), "n": len(episodes), "successes": successes,
                         "ci": list(wilson_interval(successes, len(episodes))), "episodes": episodes,
                         "latency_ms": {"p50": float(np.percentile(call_ms, 50)), "p95": float(np.percentile(call_ms, 95)),
                                        "calls": len(call_ms)}})
    finally:
        if isinstance(policy, PipePolicy):
            policy.close()
    return rows, clips, camera_map


def _confusion(rows: list[dict]) -> dict:
    return {row["tray"]: {end: sum(e["ended"] == end for e in row["episodes"]) for end in ENDS} for row in rows}


def _table(spec: str, rows, confusion, problems, plan, args) -> str:
    def columns(lines):
        widths = [max(len(str(line[i])) for line in lines) for i in range(len(lines[0]))]
        return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(line, widths)).rstrip() for line in lines)

    scores = [("tray", "success", "95% CI", "p50 ms", "p95 ms", "null do-nothing", "null random")]
    scores += [(r["tray"], f"{r['successes']}/{r['n']}", f"{r['ci'][0]:.2f}-{r['ci'][1]:.2f}",
                f"{r['latency_ms']['p50']:.2f}", f"{r['latency_ms']['p95']:.2f}",
                f"{r['null']['do_nothing']}/{r['null']['n']}", f"{r['null']['random']}/{r['null']['n']}") for r in rows]
    ended = [("asked \\ ended", *ENDS), *[(tray, *[row[e] for e in ENDS]) for tray, row in confusion.items()]]
    text = f"policy {spec}, seeds {args.seeds} ({plan['seeds'][0]} to {plan['seeds'][-1]})\n"
    text += columns(scores) + "\n\n" + columns(ended)
    text += "\nnull checks: " + ("pass" if not problems else "FAIL: " + "; ".join(problems))
    if args.trial is not None:
        text += f"\nTRIAL: only {args.trial} seeds; not a score"
    if args.seeds == DIAGNOSIS_BLOCK:
        text += "\nDIAGNOSIS: the video seeds, chosen before any render; clips only, not a score"
    if args.seeds.startswith(h.SEED_LIST):
        text += f"\nDIAGNOSIS: the demonstration seeds {', '.join(str(x) for x in plan['seeds'])} replayed on one tray; not a score"
    return text


def result_digest(result: dict) -> str:
    canonical = json.dumps(result, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _run(args, argv, seed_blocks, env_factory, max_steps) -> int:
    started = time.time()
    plan = _plan(args, seed_blocks)
    command_args = argv if argv is not None else sys.argv[1:]
    trace_path, traces = None, None
    if args.trace_out is not None:
        trace_path = Path(args.trace_out)
        _need(trace_path == Path(trace_path.name) and trace_path.name not in {"", "..", "result.json", "table.txt",
              "videos", "videos.json"} and not args.trace_out.endswith("/") and "\0" not in args.trace_out,
              f"--trace-out {args.trace_out!r} must name a separate file inside the new run folder")
        traces = []
        # Keep the saved scoring command independent of diagnostic output options.
        command_args = [arg for i, arg in enumerate(command_args)
                        if arg != "--trace-out" and not arg.startswith("--trace-out=")
                        and (i == 0 or command_args[i - 1] != "--trace-out")]
    env = env_factory()
    staging = Path(tempfile.mkdtemp(prefix="sort-harness-"))
    try:
        nulls, problems = _null_checks(env, plan, max_steps)
        rows, clips, camera_map = _score(env, args.policy, plan, staging, max_steps, traces=traces,
                                         one_camera=args.one_camera)
        for row in rows:
            row["null"] = nulls[row["tray"]]
        confusion = _confusion(rows)
        table = _table(args.policy, rows, confusion, problems, plan, args)
        try:
            folder = new_run_folder(Path(args.runs_dir), "sort-harness")
        except OSError as err:
            if trace_path is None:
                raise
            raise h.HarnessError(f"--trace-out {args.trace_out!r}: " + " ".join(str(err).splitlines())) from None
        if plan["video"]:
            shutil.copytree(staging, folder / "videos")
            (folder / "videos.json").write_text(json.dumps(
                {"note": "front view beside wrist view, 20 frames per second; the label is the simulator's success flag",
                 "clips": clips}, indent=2) + "\n")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    passed = (not problems and args.trial is None and not args.seeds.startswith(h.SEED_LIST)
              and args.seeds != DIAGNOSIS_BLOCK)
    result = {
        "command": ["env", "-u", "PYTHONPATH", "MUJOCO_GL=egl", "uv", "run", "python", "-m", "rll.sort_harness",
                    *command_args],
        "task": "sort", "policy": args.policy, "seed_block": args.seeds, "seeds": list(plan["seeds"]),
        "checkpoint": args.checkpoint, "trial": args.trial, "max_steps": max_steps, "execution": plan["execution"],
        "served_env": {name: os.environ[name] for name in SERVED_ENV if name in os.environ},
        "camera_map": camera_map, "one_camera": args.one_camera, "seconds": time.time() - started, "trays": rows, "confusion": confusion,
        "null_problems": problems, "passed": passed}
    if trace_path is not None:
        try:
            with (folder / trace_path).open("x") as stream:
                json.dump({"result_sha256": result_digest(result), "episodes": traces}, stream)
                stream.write("\n")
        except OSError as err:
            raise h.HarnessError(f"--trace-out {args.trace_out!r}: " + " ".join(str(err).splitlines())) from None
    (folder / "table.txt").write_text(table + "\n")
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(table)
    print(f"{'PASS' if passed else 'FAIL'}: {folder}")
    return 0 if passed else 1


def _need(ok: bool, what: str) -> None:
    if not ok:
        raise h.HarnessError(what)


def check_result(data, seed_blocks, max_steps: int) -> None:
    """Raise unless `data` is a passing, self-consistent score. A wrong type may raise TypeError or KeyError instead."""
    _need(data["task"] == "sort", "task is not 'sort'")
    block = data["seed_block"]
    _need(not str(block).startswith(h.SEED_LIST), "a list of demonstration seeds is a diagnosis, not a score")
    _need(block != DIAGNOSIS_BLOCK, "video seeds are a diagnosis (clips only), not a score")
    _need(block in seed_blocks, f"unknown seed block {block!r}")
    _need(data["trial"] is None, "a trial run is not a score")
    _need(data["max_steps"] == max_steps, f"the episodes were not run for {max_steps} steps")
    seeds = [int(s) for s in seed_blocks[block]]
    _need(data["seeds"] == seeds, f"the seeds are not the whole {block} block")
    _need(block != "held-out" or bool((data["checkpoint"] or "").strip()), "a held-out score names no checkpoint")
    if str(data["policy"]).split(":", 1)[0] in CHECKPOINT_KINDS:
        one_camera = data.get("one_camera")   # results written before the flag existed have no key: two cameras
        _need(one_camera is None or (isinstance(one_camera, str) and one_camera in CAMERAS),
              "one_camera is neither null nor a camera name")
        _need_cameras(data["camera_map"], one_camera)
    rows = data["trays"]
    names = [row["tray"] for row in rows]
    _need(names == list(TRAYS) or (len(names) == 1 and names[0] in TRAYS), "the trays are not all three or one of them")
    problems = []
    for row in rows:
        tray, episodes, null = row["tray"], row["episodes"], row["null"]
        _need([e["seed"] for e in episodes] == seeds, f"{tray}: the episodes do not cover the seeds in order")
        _need(all(isinstance(e["success"], bool) and e["ended"] in ENDS for e in episodes), f"{tray}: a bad episode")
        _need(all(e["ended"] == tray for e in episodes if e["success"]), f"{tray}: a success that did not end in the tray")
        successes = sum(e["success"] for e in episodes)
        _need(row["sentence"] == sentence_for(tray), f"{tray}: the sentence is not the tray's")
        _need(row["n"] == len(seeds) and row["successes"] == successes, f"{tray}: n or successes disagree with the episodes")
        _need(row["ci"] == list(wilson_interval(successes, len(seeds))), f"{tray}: the interval is wrong")
        _need(0 <= row["latency_ms"]["p50"] <= row["latency_ms"]["p95"], f"{tray}: impossible latency")
        _need(null["n"] == len(seeds), f"{tray}: the null checks ran on another number of seeds")
        _need(all(type(null[k]) is int and 0 <= null[k] <= null["n"] for k in ("do_nothing", "random")),
              f"{tray}: impossible null counts")
        problems += null_verdict(null["n"], null["do_nothing"], null["random"])
    _need(data["confusion"] == _confusion(rows), "the confusion table disagrees with the episodes")
    _need(not problems and data["null_problems"] == [], f"the null checks did not pass: {problems or data['null_problems']}")
    _need(data["passed"] is True, "the run did not pass")


def _check(path: Path, seed_blocks, max_steps: int) -> int:
    try:
        check_result(json.loads(Path(path).read_text()), seed_blocks, max_steps)
    except h.HarnessError as err:
        print(f"FAIL: {path}: {err}")
        return 1
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError) as err:
        print(f"FAIL: {path}: not a readable sorting result ({type(err).__name__}: {err})")
        return 1
    print(f"PASS: {path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rll.sort_harness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="score a policy on the sorting task", allow_abbrev=False)
    score.add_argument("--policy", required=True,
                       help="do-nothing, random, expert, lerobot:DIR, lerobot-cuda:DIR or pipe:COMMAND")
    score.add_argument("--tray", default=None, help="score one tray (default: each of the three in turn)")
    score.add_argument("--seeds", default="dev", help="dev (default), tune, held-out or video (clips only)")
    score.add_argument("--checkpoint", default=None, help="the name of the checkpoint a held-out score belongs to")
    score.add_argument("--trial", type=int, default=None, metavar="N", help="first N seeds only; never passes")
    score.add_argument("--video", default="", help="comma-separated seeds to record for every tray")
    score.add_argument("--trace-out", metavar="PATH", help="write phase traces to this filename inside the new run folder")
    score.add_argument("--one-camera", choices=CAMERAS, default=None,
                       help="the checkpoint is trained on this one camera only (run H, VQ-BeT): require exactly that feed")
    score.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    score.add_argument("--n-action-steps", type=int, default=None, help="lerobot only: actions executed per prediction")
    score.add_argument("--temporal-ensemble", type=float, default=None, help="lerobot only: ACT temporal ensemble")
    check = sub.add_parser("check", help="verify a result.json", allow_abbrev=False)
    check.add_argument("result", type=Path)
    return parser


def main(argv=None, *, seed_blocks=SEED_BLOCKS, env_factory=SortEnv, max_steps: int = EPISODE_STEPS) -> int:
    args = _parser().parse_args(argv)
    if args.command == "check":
        return _check(args.result, seed_blocks, max_steps)
    try:
        return _run(args, argv, seed_blocks, env_factory, max_steps)
    except (h.HarnessError, PolicyServerError) as err:
        print(f"FAIL: {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
