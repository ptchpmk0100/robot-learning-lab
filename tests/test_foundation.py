"""Smoke test: the pinned teleop-il is importable and its simulator and scripted expert still work from this repo."""
from teleop_il.env import Env
from teleop_il.evaluation import DEV_SEEDS, evaluate
from teleop_il.expert import ExpertPolicy


def test_the_pinned_foundation_runs_the_expert_through_the_harness():
    result = evaluate(ExpertPolicy(), seeds=DEV_SEEDS[:3], env=Env())
    assert result.successes == 3
