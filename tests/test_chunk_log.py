"""The chunk log of tools/lerobot_policy_server.py: one line per model call (episode seed, action position), so the number of
actions executed per prediction can be checked from a file. Off unless an environment variable names the file.
The doubles use the real queue pattern (SmolVLA: select_action calls _get_action_chunk; ACT: predict_action_chunk);
they prove the wrapper, the real-checkpoint check is separate (docs/research/grand-plan/v16.md)."""
import importlib.util
from collections import deque
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lerobot_policy_server", ROOT / "tools" / "lerobot_policy_server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


class _QueuePolicy:
    chunk_method = "predict_action_chunk"

    def __init__(self, n_action_steps, chunk_size=50):
        self.n, self.chunk_size, self.queue, self.calls = n_action_steps, chunk_size, deque(), 0
        setattr(self, self.chunk_method, self._chunk)

    def _chunk(self, batch=None, **_):
        self.calls += 1
        return list(range(self.chunk_size))

    def select_action(self, batch=None):
        if not self.queue:
            self.queue.extend(getattr(self, self.chunk_method)(batch)[: self.n])
        return self.queue.popleft()


class _SmolLike(_QueuePolicy):
    chunk_method = "_get_action_chunk"


class _PeftLike:
    """A wrapper whose select_action is the base policy's: an attribute set on the wrapper is not what the base looks up."""

    def __init__(self, base):
        self._base = base

    def get_base_model(self):
        return self._base

    def select_action(self, batch=None):
        return self._base.select_action(batch)


def _run(policy, log, steps, seed=7):
    for position in range(steps):
        log.at(seed, position)
        policy.select_action({})


def _lines(path):
    return [tuple(map(int, line.split())) for line in Path(path).read_text().splitlines()]


@pytest.mark.parametrize("cls", [_QueuePolicy, _SmolLike])
@pytest.mark.parametrize(("k", "steps"), [(10, 95), (50, 95), (1, 4)])
def test_positions_are_multiples_of_k_and_calls_are_ceil_t_over_k(tmp_path, cls, k, steps):
    policy, log = cls(k), server.ChunkLog(tmp_path / "chunks.txt")
    log.wrap(policy)
    _run(policy, log, steps)
    rows = _lines(tmp_path / "chunks.txt")
    assert rows == [(7, p) for p in range(0, steps, k)]
    assert len(rows) == -(-steps // k) == policy.calls


def test_a_peft_wrapper_wraps_the_base_policy(tmp_path):
    base = _SmolLike(10)
    policy, log = _PeftLike(base), server.ChunkLog(tmp_path / "chunks.txt")
    log.wrap(policy)
    _run(policy, log, 30)
    assert _lines(tmp_path / "chunks.txt") == [(7, 0), (7, 10), (7, 20)]


def test_two_episodes_share_one_file_and_the_last_call_is_written_without_a_close(tmp_path):
    policy, log = _QueuePolicy(10), server.ChunkLog(tmp_path / "chunks.txt")
    log.wrap(policy)
    _run(policy, log, 25, seed=3)
    policy.queue.clear()
    _run(policy, log, 11, seed=4)
    assert _lines(tmp_path / "chunks.txt") == [(3, 0), (3, 10), (3, 20), (4, 0), (4, 10)]


def test_the_wrapper_does_not_change_the_actions(tmp_path):
    plain, wrapped = _QueuePolicy(10), _QueuePolicy(10)
    server.ChunkLog(tmp_path / "chunks.txt").wrap(wrapped)
    assert [plain.select_action({}) for _ in range(30)] == [wrapped.select_action({}) for _ in range(30)]


def test_an_existing_file_is_refused_with_one_fail_line_and_never_overwritten(tmp_path):
    path = tmp_path / "chunks.txt"
    path.write_text("keep\n")
    with pytest.raises(SystemExit) as stop:
        server.ChunkLog(path)
    assert str(stop.value).startswith("FAIL: ") and "\n" not in str(stop.value)
    assert path.read_text() == "keep\n"


def test_a_policy_without_a_chunk_method_is_refused(tmp_path):
    with pytest.raises(SystemExit) as stop:
        server.ChunkLog(tmp_path / "chunks.txt").wrap(object())
    assert str(stop.value).startswith("FAIL: ")


def test_off_by_default_and_named_by_an_environment_variable(tmp_path):
    assert server.chunk_log_from_env({}) is None
    log = server.chunk_log_from_env({server.CHUNK_LOG_ENV: str(tmp_path / "chunks.txt")})
    assert isinstance(log, server.ChunkLog) and (tmp_path / "chunks.txt").exists()
