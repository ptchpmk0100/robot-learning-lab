"""The expert gate, the halving rule and the null checks of the stress suite."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from teleop_il.evaluation import EvalResult, HoldPolicy, RandomPolicy, evaluate

from rll.condition import Condition

GATE_MIN_SUCCESSES = 90          # expert lifts at least 90 of 100; scaled by n for smaller test samples
MAX_HALVINGS = 3
NULL_HOLD_PER_100 = 0            # do-nothing: 0 of 100
NULL_RANDOM_PER_100 = 2          # random actions: at most 2 of 100


@dataclass(frozen=True)
class Calibration:
    initial: Condition
    condition: Condition         # the strength actually kept (or the last one tried when dropped)
    halvings: int
    result: EvalResult           # the expert's result at `condition`
    status: str                  # "kept", "dropped" (physical condition still unsolved) or "failed" (standard)


def passes(result: EvalResult) -> bool:
    return result.successes * 100 >= GATE_MIN_SUCCESSES * result.n


def calibrate(condition: Condition, solve: Callable[[Condition], EvalResult]) -> Calibration:
    """Run `solve` (the expert's evaluation of a condition); halve the condition while it misses the gate, at most three
    times. "standard" is never halved: missing the gate there is a failure of the run, not a hard condition."""
    current, halvings = condition, 0
    while True:
        result = solve(current)
        if passes(result):
            return Calibration(condition, current, halvings, result, "kept")
        if condition.name == "standard":
            return Calibration(condition, current, 0, result, "failed")
        if halvings == MAX_HALVINGS:
            return Calibration(condition, current, halvings, result, "dropped")
        current, halvings = current.halved(), halvings + 1


def null_problems(env, seeds) -> list[str]:
    """Do-nothing and random policies on `env` over `seeds`; an empty list means the harness is trustworthy."""
    n = len(seeds)
    problems = []
    hold = evaluate(HoldPolicy(), seeds=seeds, env=env)
    if hold.successes > NULL_HOLD_PER_100 * n // 100:
        problems.append(f"do-nothing policy succeeded {hold.successes}/{n}")
    rand = evaluate(RandomPolicy(*env.action_bounds, seed=0), seeds=seeds, env=env)
    if rand.successes > NULL_RANDOM_PER_100 * n // 100:
        problems.append(f"random policy succeeded {rand.successes}/{n}")
    return problems
