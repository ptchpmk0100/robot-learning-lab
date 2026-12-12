"""S1/A4 smoke-run findings about tools/lerobot_policy_server.py, tested without LeRobot (the module imports lerobot lazily):
the replies must not share a channel with library prints, and a checkpoint trained on a GPU must load on a machine without one."""
import importlib.util
import io
import json
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "tools" / "lerobot_policy_server.py"
spec = importlib.util.spec_from_file_location("lerobot_policy_server", SERVER)
server = importlib.util.module_from_spec(spec)
sys.modules["lerobot_policy_server"] = server
spec.loader.exec_module(server)


class _FakeAction:
    def __init__(self, values):
        self.values = np.asarray(values)

    def detach(self):
        return self

    def cpu(self):
        return self

    def __array__(self, dtype=None):
        return np.asarray(self.values, dtype=dtype)


class _FakeImage(_FakeAction):
    def permute(self, *axes):
        return _FakeImage(self.values.transpose(axes))

    def float(self):
        return _FakeImage(self.values.astype(float))

    def __truediv__(self, divisor):
        return _FakeImage(self.values / divisor)


class _FakeTorch:
    float32 = np.float32

    def __init__(self):
        self._random = np.random.default_rng(0)

    def manual_seed(self, seed):
        self._random = np.random.default_rng(seed)

    def tensor(self, values, dtype=None):
        return np.asarray(values, dtype=dtype)

    def from_numpy(self, values):
        return _FakeImage(values)

    def no_grad(self):
        return nullcontext()

    def action(self):
        return _FakeAction(self._random.random(6))


class _FakePolicy:
    def __init__(self, torch):
        self.torch = torch

    def reset(self):
        pass

    def select_action(self, batch):
        return self.torch.action()


def _served_replies(monkeypatch, requests):
    from rll import policy_wire as wire

    incoming, outgoing = io.BytesIO(), io.BytesIO()
    for request in requests:
        wire.write_frame(incoming, request)
    incoming.seek(0)
    torch = _FakeTorch()
    monkeypatch.setattr(server, "isolate_protocol_stdout", lambda: outgoing)
    monkeypatch.setattr(server, "load", lambda *args: (torch, _FakePolicy(torch), lambda batch: batch,
                                                        lambda action: action, "camera", "state"))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=incoming))
    assert server.serve("checkpoint", None) == 0
    outgoing.seek(0)
    replies = []
    while (payload := wire.read_frame(outgoing)) is not None:
        replies.append(wire.decode_reply(payload))
    return replies


def test_served_actions_are_reproducible_per_episode_seed_and_action_position(monkeypatch):
    from rll import policy_wire as wire

    image = np.zeros((2, 3, 3), dtype=np.uint8)
    act = wire.encode_request("act", state=np.zeros(6), sentence="Lift it.", image=image)
    requests = [wire.encode_request("reset", episode_seed=17), act, act,
                wire.encode_request("reset", episode_seed=99), act,
                wire.encode_request("reset", episode_seed=17), act, act,
                wire.encode_request("close")]
    replies = _served_replies(monkeypatch, requests)
    first, second, other, replay_first, replay_second = [reply["action"] for reply in replies if "action" in reply]
    assert first == replay_first and second == replay_second
    assert first != second and first != other


@pytest.mark.parametrize(("payload", "message"), [
    (b'{"op":"reset","episode_seed":17}', "missing the newline separator"),
    (b'{"op":"reset","episode_seed":17}\n\x01', "trailing bytes without an image declaration"),
    (b'{"op":"reset","episode_seed":17,"images":["front"],"image_shape":[240,320,3]}\n' + bytes(240 * 320 * 3),
     "declares both images and image_shape"),
])
def test_a_rejected_request_gets_an_error_reply_and_the_server_keeps_serving(monkeypatch, payload, message):
    from rll import policy_wire as wire

    error, reset = _served_replies(monkeypatch, [payload, wire.encode_request("reset", episode_seed=17),
                                                wire.encode_request("close")])
    assert error["ok"] is False and message in error["error"]
    assert reset == {"ok": True}


@pytest.mark.parametrize("payload", [b"{not json\n", b"{not json"])
def test_a_malformed_served_request_prints_FAIL_and_exits_1_without_a_traceback(monkeypatch, capsys, payload):
    from rll import policy_wire as wire

    incoming, outgoing = io.BytesIO(), io.BytesIO()
    wire.write_frame(incoming, payload)
    incoming.seek(0)
    torch = _FakeTorch()
    monkeypatch.setattr(server, "isolate_protocol_stdout", lambda: outgoing)
    monkeypatch.setattr(server, "load", lambda *args: (torch, _FakePolicy(torch), lambda batch: batch,
                                                        lambda action: action, "camera", "state"))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=incoming))
    assert server.serve("checkpoint", None) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("FAIL malformed policy request:")
    assert "Traceback" not in captured.out + captured.err


def test_a_print_by_a_library_cannot_corrupt_the_reply_channel():
    script = textwrap.dedent(f"""
        import importlib.util, os, sys
        spec = importlib.util.spec_from_file_location("srv", {str(SERVER)!r})
        srv = importlib.util.module_from_spec(spec); sys.modules["srv"] = srv; spec.loader.exec_module(srv)
        out = srv.isolate_protocol_stdout()
        print("Loading weights from local directory")          # what LeRobot's from_pretrained prints
        os.write(1, b"raw write to fd 1\\n")
        sys.stdout.write("more text\\n")
        srv.wire.write_frame(out, b"the reply")
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, check=False)
    assert r.returncode == 0, r.stderr.decode()
    import io

    from rll import policy_wire as wire
    stream = io.BytesIO(r.stdout)
    assert wire.read_frame(stream) == b"the reply"           # stdout holds exactly the one frame
    assert wire.read_frame(stream) is None
    for noise in (b"Loading weights from local directory", b"raw write to fd 1", b"more text"):
        assert noise in r.stderr                              # the noise is not lost, it goes to stderr


def _checkpoint(tmp_path, steps):
    (tmp_path / "policy_preprocessor.json").write_text(json.dumps({"name": "policy_preprocessor", "steps": steps}))
    return tmp_path


def test_a_processor_saved_with_device_cuda_is_overridden_to_the_device_in_use(tmp_path):
    folder = _checkpoint(tmp_path, [{"registry_name": "to_batch_processor", "config": {}},
                                    {"registry_name": "device_processor", "config": {"device": "cuda"}}])
    assert server.device_overrides(folder, "cpu") == {"preprocessor_overrides": {"device_processor": {"device": "cpu"}}}


def test_no_override_when_there_is_no_device_step_or_no_readable_processor_file(tmp_path):
    folder = _checkpoint(tmp_path, [{"registry_name": "to_batch_processor", "config": {}}])
    assert server.device_overrides(folder, "cpu") == {}
    assert server.device_overrides(tmp_path / "nowhere", "cpu") == {}
    (tmp_path / "policy_preprocessor.json").write_text("not json")
    assert server.device_overrides(tmp_path, "cpu") == {}
    (tmp_path / "policy_preprocessor.json").write_text('{"steps": 5}')
    assert server.device_overrides(tmp_path, "cpu") == {}
    (tmp_path / "policy_preprocessor.json").write_text('{"steps": [3, null]}')
    assert server.device_overrides(tmp_path, "cpu") == {}


def test_the_server_device_defaults_to_cpu(monkeypatch):
    seen = {}
    def fake_serve(checkpoint, camera_key, device, n_action_steps, temporal_ensemble):
        seen.update(device=device, n_action_steps=n_action_steps, temporal_ensemble=temporal_ensemble)
        return 0

    monkeypatch.setattr(server, "serve", fake_serve)
    monkeypatch.setattr(sys, "argv", [str(SERVER), "--checkpoint", "/checkpoint"])
    assert server.main() == 0 and seen == {"device": "cpu", "n_action_steps": None, "temporal_ensemble": None}


def test_the_server_cli_accepts_only_cpu_or_cuda(monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(SERVER), "--checkpoint", "/checkpoint", "--device", "elsewhere"])
    with pytest.raises(SystemExit) as exc:
        server.main()
    assert exc.value.code == 2


def test_one_rename_source_onto_an_image_is_the_default_camera_key():
    images = ["observation.images.camera1", "camera2", "camera3", "empty_camera_0", "empty_camera_1"]
    renames = {"observation.images.policy": "observation.images.camera1"}
    assert server.resolve_camera_key(images, renames, None) == "observation.images.policy"


def test_one_policy_image_without_a_rename_is_the_default_camera_key():
    assert server.resolve_camera_key(["observation.images.top"], {}, None) == "observation.images.top"


def test_multiple_policy_images_without_a_rename_require_a_camera_key():
    with pytest.raises(SystemExit, match=r"--camera-key.*camera1.*camera2"):
        server.resolve_camera_key(["camera1", "camera2"], {}, None)


def test_a_rename_to_a_non_image_does_not_make_its_source_a_camera_choice():
    with pytest.raises(SystemExit, match=r"valid choices.*camera1.*camera2"):
        server.resolve_camera_key(["camera1", "camera2"], {"policy": "observation.state"}, "policy")


def test_an_explicit_policy_image_or_valid_rename_source_is_accepted():
    images = ["camera1", "camera2"]
    renames = {"policy": "camera1"}
    assert server.resolve_camera_key(images, renames, "camera2") == "camera2"
    assert server.resolve_camera_key(images, renames, "policy") == "policy"


def test_the_rename_map_is_read_from_the_observation_rename_step(tmp_path):
    folder = _checkpoint(tmp_path, [
        {"registry_name": "to_batch_processor", "config": {}},
        {"registry_name": "rename_observations_processor", "config": {
            "rename_map": {"observation.images.policy": "observation.images.camera1"}}},
    ])
    assert server.read_rename_map(folder) == {"observation.images.policy": "observation.images.camera1"}


@pytest.mark.parametrize("contents", [None, "not json", '{"steps": 4}',
                                      '{"steps": [{"registry_name": "other", "config": {}}]}'])
def test_a_missing_garbled_or_absent_rename_step_means_no_renames(tmp_path, contents):
    if contents is not None:
        (tmp_path / "policy_preprocessor.json").write_text(contents)
    assert server.read_rename_map(tmp_path) == {}


def test_the_base_model_is_read_from_the_adapter_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "lerobot/smolvla_base"}))
    assert server.read_adapter_base(tmp_path) == "lerobot/smolvla_base"


@pytest.mark.parametrize("contents", [None, "{bad", "[]", "null", "{}", '{"base_model_name_or_path": null}',
                                      '{"base_model_name_or_path": ""}', '{"base_model_name_or_path": 3}'])
def test_an_unusable_adapter_config_is_refused_with_the_file_named_and_no_traceback(tmp_path, contents):
    if contents is not None:
        (tmp_path / "adapter_config.json").write_text(contents)
    with pytest.raises(SystemExit) as refused:
        server.read_adapter_base(tmp_path)
    assert "adapter_config.json" in str(refused.value)


def test_adapter_weights_without_an_adapter_config_are_refused_naming_both_files(tmp_path):
    (tmp_path / "adapter_model.safetensors").write_bytes(b"x")
    with pytest.raises(SystemExit) as refused:
        server.check_adapter_files(tmp_path)
    assert "adapter_model.safetensors" in str(refused.value) and "adapter_config.json" in str(refused.value)
    server.check_adapter_files(tmp_path / "nothing-here")           # no adapter files at all is not an adapter: no error
