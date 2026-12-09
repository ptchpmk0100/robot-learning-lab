"""S1/A4 smoke-run findings about tools/lerobot_policy_server.py, tested without LeRobot (the module imports lerobot lazily):
the replies must not share a channel with library prints, and a checkpoint trained on a GPU must load on a machine without one."""
import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "tools" / "lerobot_policy_server.py"
spec = importlib.util.spec_from_file_location("lerobot_policy_server", SERVER)
server = importlib.util.module_from_spec(spec)
sys.modules["lerobot_policy_server"] = server
spec.loader.exec_module(server)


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
