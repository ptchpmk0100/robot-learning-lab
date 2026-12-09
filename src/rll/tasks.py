"""The tasks that have episodes (K1): lift and place, each with three paraphrases of its instruction and a test that reads
an episode's ARRAYS to say whether the episode performs the task. The test is independent of any label: a sentence is
only trusted for an episode whose arrays perform its task.

  lift   the cube's bottom is above the foundation's lift threshold in the last row (the demo ends held up), and, if the
         start state stores a target, not over it (held over its target it is an unfinished place)
  place  in the last row the cube rests on the table (bottom under the place rule's limit) within the place tolerance of
         the target stored in the start state; a lift that ends back on the table elsewhere is not a place

Reach (H1) has no episodes, so it has no entry here."""
from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from teleop_il.env import CUBE_HALF, LIFT_THRESHOLD

from rll.place import MAX_BOTTOM, TOLERANCE

_SENTENCE_STREAM = 0x4B31       # "K1": the choice of paraphrase has its own stream; it is not a seed block


@dataclass(frozen=True)
class Task:
    name: str
    sentences: tuple[str, ...]
    performs: Callable


def _last_bottom(episode) -> float:
    return float(episode.cube_pose[-1][2]) - CUBE_HALF


def _distance_to_target(episode):
    """Cube to stored target in x and y in the last row, or None for an episode with no stored target (lift data)."""
    target = episode.initial_state.get("target")
    if target is None:
        return None
    return float(np.linalg.norm(np.asarray(episode.cube_pose[-1][:2], float) - np.asarray(target, float)[:2]))


def _performs_lift(episode) -> bool:
    distance = _distance_to_target(episode)
    return bool(_last_bottom(episode) > LIFT_THRESHOLD and (distance is None or distance > TOLERANCE))


def _performs_place(episode) -> bool:
    distance = _distance_to_target(episode)
    return bool(distance is not None and _last_bottom(episode) <= MAX_BOTTOM and distance <= TOLERANCE)


TASKS: dict[str, Task] = {
    "lift": Task("lift", ("Pick up the green cube and lift it.",
                          "Lift the green cube off the table.",
                          "Grasp the green cube and hold it up."), _performs_lift),
    "place": Task("place", ("Put the green cube on the blue marker.",
                            "Move the green cube onto the blue marker.",
                            "Pick up the green cube and set it down on the blue marker."), _performs_place),
}


def performs(task: str, episode) -> bool:
    """True if the episode's arrays perform `task` (KeyError for a name that is not in the registry)."""
    return bool(TASKS[task].performs(episode))


def sentence_for(task: str, seed: int, index: int, hold_out: int | None = None) -> str:
    """The deterministic paraphrase for an episode, optionally excluding one registered sentence by index."""
    registered = TASKS[task].sentences
    if hold_out is not None and not (isinstance(hold_out, int) and 0 <= hold_out < len(registered)):
        raise ValueError(f"hold_out {hold_out!r} is not an index of the {len(registered)} {task} sentences")
    sentences = registered if hold_out is None else tuple(sentence for i, sentence in enumerate(registered) if i != hold_out)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(index), zlib.crc32(task.encode()), _SENTENCE_STREAM]))
    return sentences[int(rng.integers(len(sentences)))]
