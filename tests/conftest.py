import os

os.environ.setdefault("MUJOCO_GL", "egl")        # camera images render without a display


# ---- F1: sessions made by the real live loop (teleop_il.live.run_session) with a fake camera and a fake clock ----------
import numpy as np
import pytest


class _Point:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


class _Result:
    def __init__(self, image, world):
        self.hand_landmarks = [image] if image else []
        self.hand_world_landmarks = [world] if world else []


def hand_landmarks(u: float, v: float, size: float = 0.2):
    """21 MediaPipe-style points: the wrist at (u, v), the palm points a fixed `size` of the image away."""
    pts = [(u, v)] * 21
    pts = [(u + size * (i % 5 - 2) / 4, v - size * (1 + i // 5) / 4) for i in range(21)]
    pts[0] = (u, v)
    return [_Point(x, y) for x, y in pts], [_Point(0.01 * (i % 5), 0.01 * (i // 5)) for i in range(21)]


class _FakeCamera:
    """Time passes only when a frame is read (30 per second), so the loop's catch-up of physics slices ends."""

    def __init__(self, now):
        self._now = now

    def read(self):
        self._now["t"] += 1.0 / 30.0
        return True, None

    def close(self):
        pass


class _FakeTracker:
    def __init__(self, hand_at):
        self._hand_at = hand_at

    def detect(self, image, ms):
        at = self._hand_at(ms / 1000.0)
        return _Result(*hand_landmarks(*at)) if at is not None else _Result(None, None)


@pytest.fixture(scope="module")
def make_session_log(tmp_path_factory):
    """make(hand_at, secs, keys=None) -> path of a session log written by the real live loop. `hand_at(t)` gives the
    wrist (u, v) in image fractions at time t, or None for no hand. `keys` maps a time in seconds to a key name."""
    from teleop_il.diagnose import SessionLog
    from teleop_il.env import Env
    from teleop_il.live import run_session
    from teleop_il.teleop import Teleop

    def make(hand_at, secs: float, keys: dict | None = None, name: str = "session.npz", attempt_secs: float | None = None):
        now = {"t": 0.0}

        def clock():
            return now["t"]

        pending = dict(keys or {})

        def last_key():
            due = [k for k in pending if k <= clock() and pending[k] is not None]
            if not due:
                return ""
            return pending.pop(min(due))

        log = SessionLog()
        env = Env()
        env.reset(0)
        from teleop_il.live import Attempts
        attempts = Attempts((600, 601), limit_s=attempt_secs) if attempt_secs else None
        run_session(_FakeCamera(now), _FakeTracker(hand_at), Teleop(), env, secs=secs, clock=clock,
                    engaged=lambda: True, log=log, last_key=last_key, attempts=attempts)
        path = tmp_path_factory.mktemp("session") / name
        log.save(path)
        return path

    return make
