"""J1a: the replay diagnostic filters with the numbers the scored filter used (not the monitor's), and says FAIL on a
malformed result instead of crashing."""
import importlib.util
import json
from dataclasses import asdict, replace
from pathlib import Path

from rll.limits import Limits

_SPEC = importlib.util.spec_from_file_location("safety_lost_seeds",
                                               Path(__file__).parents[1] / "scripts" / "safety_lost_seeds.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


def test_the_replay_uses_the_filters_limits_and_falls_back_to_limits_for_an_older_result():
    monitor = Limits.default()
    filt = replace(monitor, box_slack=(0.005, 0.005, 0.005))
    as_written = lambda lim: json.loads(json.dumps(asdict(lim)))
    assert script.replay_limits({"limits": as_written(monitor), "filter_limits": as_written(filt)}) == filt
    assert script.replay_limits({"limits": as_written(monitor)}) == monitor


def test_a_missing_or_malformed_result_prints_fail_and_exits_1(tmp_path, capsys):
    for text in (None, "not json", "[]", '{"policies": null}', '{"policies": [], "limits": {}}'):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        if text is not None:
            (folder / "result.json").write_text(text)
        assert script.main(["--result", str(folder), "--stress-result", str(folder / "none.json")]) == 1
        assert capsys.readouterr().out.startswith("FAIL")
