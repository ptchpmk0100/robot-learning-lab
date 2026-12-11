"""`python -m rll.exec_choice --policy DIR [--policy ...]`: D1 (P5-07), the execution settings chosen by the rule
written before the run (P5 draft, question 11), on `P5_TUNE_SEEDS` 8000-8099 only, never on seeds that score.

Rule: every candidate is scored on `push` with a 200 ms delay (4 control steps); a value is chosen by the largest mean
lifts over the policies given, ties to the smaller value.
1. s (steps played per request): over `--s`, with rtc at the default beta if every policy is a flow policy, else with
   naive async (rtc needs a flow policy).
2. m (ensemble weight): over `--m`, async ensemble at the chosen s.
3. beta (rtc guidance limit): over `--beta`, rtc at the chosen s; only if every policy is a flow policy.
The order (s first, then m and beta at that s) and the tie rule for m and beta (the smaller value) are this file's
reading of the draft, which names only "ties to the smaller s".

Writes choice.json in a new folder under runs/. Null checks run on push over the seeds used. `--trial N` uses only the
first N tuning seeds, is marked in choice.json and always exits 1 (the J1 pattern): a trial cannot make a choice."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rll.async_policy import BETA, check_settings
from rll.condition import PUSH
from rll.condition_env import ConditionEnv
from rll.delayed_policy import delay_steps
from rll.gate import null_problems
from rll.run_folder import new_run_folder
from rll.seeds import P5_TUNE_SEEDS

TUNE_SEEDS = P5_TUNE_SEEDS
DELAY_MS = 200
S_GRID = (5, 6, 8, 10, 12, 14, 16)            # 200 ms = 4 steps: s > 4 and s + 4 <= 20
M_GRID = (0.01, 0.05, 0.1, 0.5)               # 0.01 is ACT's default
BETA_GRID = (1.0, 2.0, 5.0, 10.0)             # 5 is the paper's default


def choose(scores: dict) -> float:
    """The value with the largest mean lifts over the policies; ties to the smaller value."""
    return min(scores, key=lambda v: (-sum(scores[v]) / len(scores[v]), v))


def is_flow(path) -> bool:
    try:
        run = json.loads((Path(path) / "run.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(run, dict) and run.get("design") == "flow"


def push_scorer():
    """Lifts of one policy folder with one setting on push at 200 ms over `seeds` (loaders cached per folder and beta)."""
    from teleop_il.evaluation import evaluate

    from rll.async_policy import AsyncPolicy
    from rll.exec_scores import load_chunk_fn
    cache = {}

    def score(path, mode, s, m, beta, seeds):
        key = (path, beta if mode == "rtc" else None)
        if key not in cache:
            cache[key] = load_chunk_fn(path, beta if beta is not None else BETA)
        chunk_fn, _ = cache[key]
        policy = AsyncPolicy(chunk_fn, delay_steps(DELAY_MS), s, mode, m=m)
        return evaluate(policy, seeds=seeds, env=ConditionEnv(PUSH)).successes
    return score


def _check_folder(path) -> None:
    from rll.exec_scores import load_chunk_fn
    load_chunk_fn(path)


def main(argv=None, *, scorer=None, has_rtc=is_flow, loader=_check_folder) -> int:
    parser = argparse.ArgumentParser(prog="rll.exec_choice", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    parser.add_argument("--policy", action="append", required=True, help="a policy folder (repeatable)")
    parser.add_argument("--s", type=int, action="append", help=f"candidate horizons (default {S_GRID})")
    parser.add_argument("--m", type=float, action="append", help=f"candidate ensemble weights (default {M_GRID})")
    parser.add_argument("--beta", type=float, action="append", help=f"candidate rtc limits (default {BETA_GRID})")
    parser.add_argument("--trial", type=int, help="use only the first N tuning seeds; marked, always exits 1")
    args = parser.parse_args(argv)
    started = time.time()
    s_grid, m_grid, beta_grid = tuple(args.s or S_GRID), tuple(args.m or M_GRID), tuple(args.beta or BETA_GRID)
    d = delay_steps(DELAY_MS)
    try:                                              # impossible settings: FAIL before any run
        if args.trial is not None and not 1 <= args.trial <= len(TUNE_SEEDS):
            raise ValueError(f"--trial takes 1 to {len(TUNE_SEEDS)} seeds, not {args.trial}")
        for s in s_grid:
            check_settings(d, s, "naive")
    except ValueError as e:
        print(f"FAIL: {e}")
        return 1
    from rll.exec_scores import PolicyFolderError
    for path in args.policy:                          # a malformed folder: FAIL before any run, never a traceback
        try:
            loader(path)
        except PolicyFolderError as e:
            print(f"FAIL: malformed policy folder: {e}")
            return 1
    rtc = all(has_rtc(p) for p in args.policy)
    seeds = TUNE_SEEDS[:args.trial] if args.trial is not None else TUNE_SEEDS
    score = scorer or push_scorer()

    folder = new_run_folder(Path(args.runs_dir), "exec-choice")
    problems = null_problems(ConditionEnv(PUSH), seeds)
    s_mode = "rtc" if rtc else "naive"
    s_scores = {s: [score(p, s_mode, s, M_GRID[0], BETA if rtc else None, seeds) for p in args.policy] for s in s_grid}
    s = choose(s_scores)
    m_scores = {m: [score(p, "ensemble", s, m, None, seeds) for p in args.policy] for m in m_grid}
    m = choose(m_scores)
    beta_scores = {b: [score(p, "rtc", s, M_GRID[0], b, seeds) for p in args.policy] for b in beta_grid} if rtc else {}
    beta = choose(beta_scores) if rtc else None
    ok = not problems and args.trial is None
    choice = {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.exec_choice",
                          *(argv if argv is not None else sys.argv[1:])],
              "policies": list(args.policy), "scene": PUSH.name, "delay_ms": DELAY_MS, "seeds": [seeds[0], seeds[-1]],
              "n": len(seeds), "trial": args.trial, "null_problems": problems,
              "s": s, "s_chosen_by": s_mode, "m": m, "beta": beta,
              "scores": {"s": {str(k): v for k, v in s_scores.items()}, "m": {str(k): v for k, v in m_scores.items()},
                         "beta": {str(k): v for k, v in beta_scores.items()}},
              "seconds": time.time() - started, "passed": ok}
    (folder / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(f"s = {s} (by {s_mode}), m = {m}, beta = {beta}  on {len(seeds)} tuning seeds"
          + (f"  TRIAL of {args.trial} seeds: not a choice" if args.trial is not None else ""))
    print(f"{'PASS' if ok else 'FAIL'}: {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
