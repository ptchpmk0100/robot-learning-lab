"""S1/A2 seam 3: a policy that lives in another process (LeRobot needs numpy<2.3, the main environment has 2.5) is called
through a pipe. The tests use a stand-in server that speaks the real wire format (tests/fake_policy_server.py)."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

from rll import policy_wire as wire
from rll.pipe_policy import PipePolicy, PolicyServerError

FAKE = [sys.executable, str(Path(__file__).parent / "fake_policy_server.py")]
STATE = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
IMAGE = np.full((96, 128, 3), 2, np.uint8)


def _obs(**extra):
    return {"joint_pos": STATE, "sentence": "Lift the green cube off the table.", "image": IMAGE, **extra}


def test_a_frame_written_is_the_frame_read_and_a_clean_end_of_stream_is_none():
    stream = io.BytesIO()
    wire.write_frame(stream, b"abc")
    wire.write_frame(stream, b"")
    stream.seek(0)
    assert wire.read_frame(stream) == b"abc" and wire.read_frame(stream) == b"" and wire.read_frame(stream) is None


def test_a_frame_cut_short_is_an_error_not_a_silent_none():
    stream = io.BytesIO()
    wire.write_frame(stream, b"abcdef")
    with pytest.raises(EOFError):
        wire.read_frame(io.BytesIO(stream.getvalue()[:-2]))


def test_a_request_carries_state_sentence_and_the_image_bytes_unchanged():
    header, image = wire.decode_request(wire.encode_request("act", state=STATE, sentence="Pick it up.", image=IMAGE))
    assert header["op"] == "act" and header["sentence"] == "Pick it up." and header["state"] == pytest.approx(list(STATE))
    assert image.shape == (96, 128, 3) and image.dtype == np.uint8 and (image == 2).all()


def test_a_reset_request_carries_the_episode_seed():
    header, image = wire.decode_request(wire.encode_request("reset", episode_seed=40_017))
    assert header["op"] == "reset" and header["episode_seed"] == 40_017 and image is None


def test_the_policy_returns_the_servers_action_as_six_floats():
    with PipePolicy(FAKE) as policy:
        action = policy(_obs())
    assert action == pytest.approx(STATE) and action.shape == (6,)


def test_reset_reaches_the_server():
    with PipePolicy(FAKE) as policy:
        before = policy(_obs())
        policy.reset()
        after = policy(_obs())
    assert after - before == pytest.approx(np.ones(6))                     # the stand-in adds the number of resets seen


def test_the_sentence_and_the_image_arrive_as_sent():
    with PipePolicy(FAKE) as policy:
        policy(_obs())
        assert policy.last_reply["sentence"] == "Lift the green cube off the table."
        assert policy.last_reply["image_sum"] == 2 * 96 * 128 * 3


def test_a_server_that_dies_is_a_named_error_with_its_exit_status():
    with PipePolicy(FAKE + ["--die-after", "1"]) as policy:
        policy(_obs())
        with pytest.raises(PolicyServerError, match="exit status 3"):
            policy(_obs())


def test_a_server_that_reports_an_error_is_a_named_error_with_its_text():
    with PipePolicy(FAKE + ["--bad-reply"]) as policy, pytest.raises(PolicyServerError, match="the policy refused"):
        policy(_obs())


def test_a_command_that_cannot_start_is_a_named_error():
    with pytest.raises(PolicyServerError, match="could not start"):
        PipePolicy(["/nonexistent/server"])


@pytest.mark.parametrize("flag, text", [("--garbage", "not valid JSON"), ("--no-action", "no action"),
                                        ("--list-reply", "not a JSON object")])
def test_a_reply_that_is_not_a_well_formed_answer_is_a_named_error_not_a_traceback(flag, text):
    with PipePolicy(FAKE + [flag]) as policy, pytest.raises(PolicyServerError, match=text):
        policy(_obs())


def test_text_printed_on_the_servers_stdout_is_a_named_error_not_a_memory_error():
    """LeRobot prints 'Loading weights from local directory' on stdout; its first eight bytes read as a frame length of
    about 2e19 and the harness died with MemoryError (S1/A4 smoke run). It must be a PolicyServerError that says why."""
    with PipePolicy(FAKE + ["--noise"]) as policy, pytest.raises(PolicyServerError, match="stdout"):
        policy.reset()


def test_a_frame_length_beyond_the_limit_is_refused_before_it_is_read():
    stream = io.BytesIO(wire._LENGTH.pack(wire.MAX_FRAME + 1) + b"x")
    with pytest.raises(ValueError, match="frame"):
        wire.read_frame(stream)
    ok = io.BytesIO()
    wire.write_frame(ok, b"abc")
    ok.seek(0)
    assert wire.read_frame(ok) == b"abc"
