"""The expert gate, the halving rule and the null checks of the stress suite."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from teleop_il.evaluation import EvalResult, HoldPolicy, RandomPolicy, evaluate

from rll.condition import Condition

GATE_MIN_SUCCESSES = 90          # expert lifts at least 90 of 100; scaled by n for smaller test samples
MAX_HALVINGS = 3
NULL_HOLD_PER_100 = 0            # do-nothing: 0 of 100
NULL_RANDOM_PER_100 = 2          # random actions: at most 2 of 100
PUSH_MAX_FOUNDATION = 50         # the unmodified expert may lift at most 50 of 100 on a push (it must need reaction)
PUSH_RAISE_FACTOR = 1.5          # written before the run: while it lifts more, raise the push speed by this factor,
PUSH_MAX_RAISES = 3              # at most this many times; the gate itself is never loosened


@dataclass(frozen=True)
class Calibration:
    initial: Condition
    condition: Condition         # the strength actually kept (or the last one tried when dropped)
    halvings: int
    result: EvalResult           # the expert's result at `condition`
    status: str                  # "kept", "dropped" (physical condition still unsolved) or "failed" (standard)


def lifts_at_least(successes: int, n: int, per_100: int) -> bool:
    """At least `per_100` successes of 100, scaled to a sample of `n`."""
    return successes * 100 >= per_100 * n


def at_most_push_limit(result: EvalResult) -> bool:
    return result.successes * 100 <= PUSH_MAX_FOUNDATION * result.n


def passes(result: EvalResult) -> bool:
    return lifts_at_least(result.successes, result.n, GATE_MIN_SUCCESSES)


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


def strengthen(condition: Condition, reference_solve: Callable[[Condition], EvalResult]
               ) -> tuple[Condition, int, EvalResult]:
    """The push-strength rule: while the unmodified expert (`reference_solve`) lifts more than 50 of 100, raise the push
    speed by 1.5, at most three times. Returns the strength reached, the raises used and the unmodified expert's result
    there. Raising only; the expert's own gate is judged afterwards and is never loosened."""
    current, raises = condition, 0
    while True:
        result = reference_solve(current)
        if at_most_push_limit(result) or raises == PUSH_MAX_RAISES:
            return current, raises, result
        current, raises = current.raised(PUSH_RAISE_FACTOR), raises + 1


def null_counts(env, seeds, wrap=lambda policy: policy) -> tuple[int, int]:
    """(do-nothing successes, random successes) on `env` over `seeds`. `wrap` is applied to each null policy, to check a
    path (a filter, say) that sits between a policy and the environment."""
    hold = evaluate(wrap(HoldPolicy()), seeds=seeds, env=env)
    rand = evaluate(wrap(RandomPolicy(*env.action_bounds, seed=0)), seeds=seeds, env=env)
    return hold.successes, rand.successes


def null_verdict(n: int, hold: int, rand: int) -> list[str]:
    """The problems in the counts of `null_counts` over `n` seeds; an empty list means the harness is trustworthy."""
    problems = []
    if hold > NULL_HOLD_PER_100 * n // 100:
        problems.append(f"do-nothing policy succeeded {hold}/{n}")
    if rand > NULL_RANDOM_PER_100 * n // 100:
        problems.append(f"random policy succeeded {rand}/{n}")
    return problems


def null_problems(env, seeds, wrap=lambda policy: policy) -> list[str]:
    """Do-nothing and random policies on `env` over `seeds`; an empty list means the harness is trustworthy."""
    return null_verdict(len(seeds), *null_counts(env, seeds, wrap))
