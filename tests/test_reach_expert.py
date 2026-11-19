"""H1 seam 2: the IK expert reaches the target and reads only the observation; it is the proof the task is solvable."""
import numpy as np
from teleop_il.evaluation import evaluate

from rll.reach import ReachEnv
from rll.reach_expert import ReachExpert
from rll.seeds import DEV_V2

FEW = DEV_V2[:8]


def test_the_expert_reaches_the_target_on_every_seed_of_a_small_sample():
    result = evaluate(ReachExpert(), seeds=FEW, env=ReachEnv())
    assert result.successes == len(FEW), result.per_seed


def test_the_expert_reads_only_the_target_from_the_observation():
    expert = ReachExpert()
    action = expert({"target": np.array([0.25, 0.05, 0.10])})
    assert action.shape == (6,)


def test_the_expert_forgets_its_state_on_reset():
    expert = ReachExpert()
    env = ReachEnv()
    obs = env.reset(FEW[0])
    first = [expert(obs) for _ in range(3)]
    expert.reset()
    again = [expert(obs) for _ in range(3)]
    assert np.allclose(first, again)
