"""G2a seam 2: the scripted stack expert, judged only by the stacked rule of the simulator; a cube held on the base (jaws
closed) never counts."""
import numpy as np
import pytest
from teleop_il.expert import APPROACH_STEPS, DESCEND_STEPS

from rll.seeds import STACK_DEMO_SEEDS
from rll.stack import StackEnv
from rll.stack_expert import StackExpert

SEEDS = STACK_DEMO_SEEDS[:10]


@pytest.fixture(scope="module")
def env():
    return StackEnv()


def _episode(env, expert, seed, max_steps=300):
    obs = env.reset(seed)
    expert.reset()
    for step in range(max_steps):
        obs = env.step(expert(obs))
        if env.success():
            return step + 1
    return None


def test_the_expert_stacks_the_cube_and_finishes_with_room_in_the_episode(env):
    expert = StackExpert()
    steps = [_episode(env, expert, s) for s in SEEDS]
    assert sum(s is not None for s in steps) >= 9
    assert max(s for s in steps if s is not None) <= 270            # the harness stops at 300 control steps


class _NeverRelease(StackExpert):
    """The expert's motion with the jaws kept closed: the cube is held on top of the base."""

    def __call__(self, obs):
        q = super().__call__(obs)
        if self._step > APPROACH_STEPS + DESCEND_STEPS:                 # open on the way in, closed from the grasp on
            q[5] = self.closed
        return q


def test_a_cube_held_on_the_base_does_not_count(env):
    expert = _NeverRelease()
    expert.retreat = False
    for seed in SEEDS[:3]:
        assert _episode(env, expert, seed) is None
        assert np.linalg.norm(env.cube_position()[:2] - env.base_position()[:2]) < 0.02   # it was on the base


def test_the_base_stays_where_it_was(env):
    expert = StackExpert()
    for seed in SEEDS[:3]:
        start = env.reset(seed)["base_pose"][:2]
        _episode(env, expert, seed)
        assert np.linalg.norm(env.base_position()[:2] - start) < 0.01
