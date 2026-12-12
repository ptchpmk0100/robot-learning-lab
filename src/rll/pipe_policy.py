"""A policy that runs in another process and is called through a pipe (S1/A2). Wire format: `rll.policy_wire`.

The harness-side half: `PipePolicy(command)` starts the server, and calling it with an observation (`joint_pos`, `sentence`,
and `image` or, for named cameras, `images`) returns six joint targets. Nothing else of the observation is sent. A server that cannot start, dies, or reports an error raises `PolicyServerError`
with the reason, so a harness can print FAIL and exit 1 instead of a traceback."""
from __future__ import annotations

import subprocess

import numpy as np

from rll import policy_wire as wire


class PolicyServerError(RuntimeError):
    pass


class PipePolicy:
    needs_image = True

    def __init__(self, command: list[str]) -> None:
        self.last_reply: dict = {}
        self._proc = None
        try:
            self._proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except OSError as err:
            raise PolicyServerError(f"could not start the policy server {command[0]!r}: {err}") from err

    def _ask(self, request: bytes) -> dict:
        proc = self._proc
        try:
            wire.write_frame(proc.stdin, request)
            payload = wire.read_frame(proc.stdout)
        except (BrokenPipeError, EOFError):
            payload = None
        except ValueError as err:       # text where a frame should be: something wrote on the server's stdout
            proc.kill()
            raise PolicyServerError(f"the policy server wrote something that is not a frame; a library probably printed on "
                                    f"its stdout, which carries the replies ({err})") from err
        if payload is None:
            try:
                status = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                status = "killed after a cut-off reply"
            raise PolicyServerError(f"the policy server ended without a reply (exit status {status})")
        try:
            reply = wire.decode_reply(payload)
        except wire.WireFormatError as err:
            raise PolicyServerError(f"the policy server sent an invalid reply: {err} ({payload[:60]!r})") from err
        except ValueError as err:
            raise PolicyServerError(f"the policy server sent a reply that is not valid JSON: {payload[:60]!r} ({err})") from err
        if not reply.get("ok"):
            raise PolicyServerError(f"the policy server reported an error: {reply.get('error', 'no reason given')}")
        self.last_reply = reply
        return reply

    def reset(self, episode_seed: int | None = None) -> None:
        self._ask(wire.encode_request("reset", episode_seed=episode_seed))

    def __call__(self, obs) -> np.ndarray:
        camera = {"images": obs["images"]} if "images" in obs else {"image": obs["image"]}
        reply = self._ask(wire.encode_request("act", state=obs["joint_pos"], sentence=obs.get("sentence", ""), **camera))
        if "action" not in reply:
            raise PolicyServerError("the policy server answered ok but sent no action")
        try:
            action = np.asarray(reply["action"], dtype=float)
        except (TypeError, ValueError) as err:
            raise PolicyServerError(f"the policy server sent an action that is not numbers: {reply['action']!r}") from err
        if action.shape != (6,) or not np.all(np.isfinite(action)):
            raise PolicyServerError(f"the policy server returned an action that is not six finite numbers: {reply['action']!r}")
        return action

    def close(self) -> None:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            wire.write_frame(proc.stdin, wire.encode_request("close"))
            proc.stdin.close()
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
