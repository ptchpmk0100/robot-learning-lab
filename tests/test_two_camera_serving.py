"""Two named cameras over the policy pipe (sorting task): the wire, the client, and the server's mapping of request cameras
to a checkpoint's image inputs. Tested without LeRobot (the server imports it lazily)."""
import importlib.util
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_policy_server_hygiene import _FakePolicy, _FakeTorch

from rll import policy_harness as h
from rll import policy_wire as wire
from rll.pipe_policy import PipePolicy

ROOT = Path(__file__).resolve().parents[1]
FAKE = [sys.executable, str(Path(__file__).parent / "fake_policy_server.py")]
_spec = importlib.util.spec_from_file_location("lerobot_policy_server_two", ROOT / "tools" / "lerobot_policy_server.py")
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)

FRONT = np.full((240, 320, 3), 3, np.uint8)
WRIST = np.full((240, 320, 3), 5, np.uint8)
BOTH = ["front", "wrist"]
OBS = "observation.images."
SMOL_INPUTS = [OBS + n for n in ("camera1", "camera2", "camera3", "empty_camera_0", "empty_camera_1")]


# ---- wire and client ----------------------------------------------------------------------------------------------

def test_a_request_carries_each_named_image_unchanged():
    payload = wire.encode_request("act", state=np.zeros(6), sentence="Sort.", images={"front": FRONT, "wrist": WRIST})
    header, images = wire.decode_request(payload)
    assert list(images) == BOTH and header["sentence"] == "Sort."
    assert np.array_equal(images["front"], FRONT) and np.array_equal(images["wrist"], WRIST)
    assert set(header) == {"op", "sentence", "state", "images"}


@pytest.mark.parametrize("bad", [FRONT.astype(float), np.zeros((96, 128, 3), np.uint8), FRONT[..., 0]])
def test_a_named_image_of_the_wrong_type_or_shape_is_refused_not_converted(bad):
    with pytest.raises(ValueError, match="front"):
        wire.encode_request("act", state=np.zeros(6), images={"front": bad, "wrist": WRIST})


def test_named_images_and_a_single_image_together_or_no_camera_at_all_are_refused():
    with pytest.raises(ValueError, match="both"):
        wire.encode_request("act", image=FRONT, images={"front": FRONT})
    with pytest.raises(ValueError, match="no camera"):
        wire.encode_request("act", images={})


def test_a_named_request_with_missing_bytes_is_refused():
    payload = wire.encode_request("act", state=np.zeros(6), images={"front": FRONT, "wrist": WRIST})
    with pytest.raises(ValueError, match="bytes"):
        wire.decode_request(payload[:-1])


def test_a_single_image_request_is_byte_for_byte_what_it_was():
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    assert wire.encode_request("act", state=[0.5], sentence="a", image=image) == (
        b'{"op": "act", "sentence": "a", "state": [0.5], "image_shape": [2, 2, 3]}\n' + bytes(range(12)))


def test_the_client_sends_both_cameras_and_nothing_else_from_the_observation():
    obs = {"joint_pos": np.zeros(6), "sentence": "Sort.", "images": {"front": FRONT, "wrist": WRIST},
           "cube_pose": np.arange(7.0), "target_tray": "left"}
    with PipePolicy(FAKE) as policy:
        policy(obs)
        reply = policy.last_reply
    assert reply["image_sums"] == {"front": int(FRONT.sum()), "wrist": int(WRIST.sum())}
    assert reply["header_keys"] == ["images", "op", "sentence", "state"]


# ---- the camera map ------------------------------------------------------------------------------------------------

def test_inputs_named_like_the_cameras_are_fed_directly():
    assert server.resolve_camera_map("act", [OBS + "front", OBS + "wrist"], {}, BOTH) == {
        OBS + "front": "front", OBS + "wrist": "wrist"}


def test_a_smolvla_rename_map_is_followed_and_its_placeholder_slots_stay_empty():
    renames = {OBS + "front": OBS + "camera1", OBS + "wrist": OBS + "camera2"}
    assert server.resolve_camera_map("smolvla", SMOL_INPUTS, renames, BOTH) == {OBS + "front": "front", OBS + "wrist": "wrist"}


def test_a_checkpoint_that_uses_one_of_the_two_cameras_is_fed_that_one():
    assert server.resolve_camera_map("act", [OBS + "wrist"], {}, BOTH) == {OBS + "wrist": "wrist"}


@pytest.mark.parametrize("kind, inputs, renames, cameras", [
    ("act", [OBS + "front", OBS + "wrist"], {}, ["front"]),                                  # input the request lacks
    ("smolvla", [OBS + "front", OBS + "wrist"], {}, ["front"]),                              # same, not a placeholder
    ("act", [OBS + "front", OBS + "top"], {}, BOTH),
    ("smolvla", SMOL_INPUTS, {OBS + "front": OBS + "camera1", OBS + "wrist": OBS + "camera2"}, ["front"]),
    ("smolvla", SMOL_INPUTS, {OBS + "policy": OBS + "camera1"}, BOTH),                       # an old one-camera checkpoint
    ("act", [OBS + "camera1", OBS + "camera2"], {OBS + "front": OBS + "camera1"}, BOTH),     # ACT has no placeholders
])
def test_a_checkpoint_that_needs_a_camera_the_request_lacks_is_refused(kind, inputs, renames, cameras):
    with pytest.raises(SystemExit, match="needs"):
        server.resolve_camera_map(kind, inputs, renames, cameras)


@pytest.mark.parametrize("inputs, renames", [
    (SMOL_INPUTS, {OBS + "front": OBS + "camera1", OBS + "wrist": OBS + "camera1"}),         # two cameras onto one input
    ([OBS + "wrist", OBS + "camera2"], {OBS + "front": OBS + "wrist"}),                      # renamed onto a camera's input
])
def test_two_cameras_for_one_input_are_ambiguous(inputs, renames):
    with pytest.raises(SystemExit, match="ambiguous"):
        server.resolve_camera_map("smolvla", inputs, renames, BOTH)


def test_placeholder_inputs_with_no_rename_map_match_nothing_and_are_refused():
    with pytest.raises(SystemExit, match="no image input"):
        server.resolve_camera_map("smolvla", SMOL_INPUTS, {}, BOTH)


@pytest.mark.parametrize("text", ["", "front,", "front,front", "front,../x"])
def test_a_bad_camera_list_is_refused(text):
    with pytest.raises(SystemExit):
        server.parse_cameras(text)


# ---- serve -----------------------------------------------------------------------------------------------------------

def _serve(monkeypatch, requests, camera_slot, **kw):
    incoming, outgoing, batches = io.BytesIO(), io.BytesIO(), []
    for request in requests:
        wire.write_frame(incoming, request)
    incoming.seek(0)
    torch = _FakeTorch()
    seen_load = []

    def load(*args):
        seen_load.append(args)
        return torch, _FakePolicy(torch), lambda batch: batches.append(batch) or batch, lambda a: a, camera_slot, "state"

    monkeypatch.setattr(server, "isolate_protocol_stdout", lambda: outgoing)
    monkeypatch.setattr(server, "load", load)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=incoming))
    assert server.serve("checkpoint", None, **kw) == 0
    outgoing.seek(0)
    replies = []
    while (payload := wire.read_frame(outgoing)) is not None:
        replies.append(wire.decode_reply(payload))
    return replies, batches, seen_load


RESET = wire.encode_request("reset", episode_seed=1)
NAMED = wire.encode_request("act", state=np.zeros(6), sentence="Sort.", images={"front": FRONT, "wrist": WRIST})


def test_each_camera_reaches_its_own_input_scaled_and_channels_first(monkeypatch):
    camera_map = {OBS + "front": "front", OBS + "wrist": "wrist"}
    replies, (batch,), (args,) = _serve(monkeypatch, [RESET, NAMED], camera_map, cameras=BOTH)
    assert set(batch) == {"state", OBS + "front", OBS + "wrist", "task"} and batch["task"] == "Sort."
    for name, value in (("front", 3), ("wrist", 5)):
        image = np.asarray(batch[OBS + name])
        assert image.shape == (3, 240, 320) and np.allclose(image, value / 255.0)
    assert replies[0] == {"ok": True, "cameras": camera_map} and "action" in replies[1] and args[5] == BOTH


def test_a_request_without_a_needed_camera_is_an_error_reply(monkeypatch):
    only_front = wire.encode_request("act", state=np.zeros(6), images={"front": FRONT})
    replies, batches, _ = _serve(monkeypatch, [RESET, only_front], {OBS + "wrist": "wrist"}, cameras=BOTH)
    assert replies[1]["ok"] is False and "wrist" in replies[1]["error"] and batches == []


def test_named_and_single_image_requests_do_not_cross(monkeypatch):
    single = wire.encode_request("act", state=np.zeros(6), image=FRONT)
    replies, batches, _ = _serve(monkeypatch, [RESET, NAMED], "camera")
    assert replies[0] == {"ok": True} and replies[1]["ok"] is False and "--cameras" in replies[1]["error"]
    replies, batches, _ = _serve(monkeypatch, [RESET, single], {OBS + "front": "front"}, cameras=BOTH)
    assert replies[1]["ok"] is False and batches == []


def test_the_single_camera_server_loads_with_the_same_five_arguments(monkeypatch):
    _, _, (args,) = _serve(monkeypatch, [], "camera")
    assert args == ("checkpoint", None, "cpu", None, None)


def test_the_cameras_option_reaches_serve_and_excludes_camera_key(monkeypatch):
    seen = {}
    monkeypatch.setattr(server, "serve", lambda *a, **kw: seen.update(a=a, kw=kw) or 0)
    monkeypatch.setattr(sys, "argv", ["s", "--checkpoint", "/c", "--cameras", "front,wrist", "--n-action-steps", "7"])
    assert server.main() == 0 and seen["kw"] == {"cameras": BOTH} and seen["a"][3] == 7
    monkeypatch.setattr(sys, "argv", ["s", "--checkpoint", "/c", "--cameras", "front", "--camera-key", "x"])
    with pytest.raises(SystemExit):
        server.main()


def test_the_harness_server_command_for_one_camera_is_unchanged():
    assert "--cameras" not in h._server_command("lerobot", "/tmp")


TRAYS = ("left", "middle", "right")


def test_state_is_unchanged_when_the_checkpoint_takes_what_the_request_carries():
    state = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert server.state_for(state, "Put the green cube in the left tray.", 6) is state
    assert server.state_for(state, "anything", None) is state


@pytest.mark.parametrize("index", range(3))
def test_a_nine_value_checkpoint_gets_the_tray_one_hot_after_the_six_joints(index):
    state = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    fed = server.state_for(state, f"Put the green cube in the {TRAYS[index]} tray.", 9)
    assert fed[:6] == state and fed[6:] == [1.0 if i == index else 0.0 for i in range(3)]
    assert state == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


@pytest.mark.parametrize("sentence, state_dim, joints", [
    ("Put the green cube in the top tray.", 9, 6), ("", 9, 6), ("Put the green cube in the left tray.", 7, 6),
    ("Put the green cube in the left tray.", 9, 5), ("Put the green cube in the left tray.", 6, 9)])
def test_a_mismatch_is_refused_with_a_clear_message(sentence, state_dim, joints):
    with pytest.raises(ValueError, match="state values|cannot tell the tray"):
        server.state_for([0.0] * joints, sentence, state_dim)
