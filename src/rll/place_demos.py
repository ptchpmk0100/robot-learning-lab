"""`python -m rll.place_demos`: scripted-expert place demonstrations on the demo seeds 5000-5099, written to a NEW dataset
folder under runs/ (`dataset/` inside it, the foundation's format, each episode's start state holds its target).
Exit 0 only if every demonstration places the cube (judged from simulator state)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from teleop_il.dataset import DatasetWriter, record_episode

from rll.place import PlaceEnv
from rll.place_expert import PlaceExpert
from rll.run_folder import new_run_folder
from rll.seeds import PLACE_DEMO_SEEDS


def main(argv=None, *, seeds=PLACE_DEMO_SEEDS, expert_factory=PlaceExpert) -> int:
    parser = argparse.ArgumentParser(prog="rll.place_demos", description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="parent of the new run folder (default: runs)")
    args = parser.parse_args(argv)
    if not set(seeds) <= set(PLACE_DEMO_SEEDS):
        parser.error("demonstrations are recorded only on the place demo block 5000-5099")
    started = time.time()
    folder = new_run_folder(Path(args.runs_dir), "place-demos")
    env, expert = PlaceEnv(), expert_factory()
    writer, successes = DatasetWriter(folder / "dataset"), 0
    for seed in seeds:
        episode = record_episode(env, expert, seed, "expert")
        writer.add(episode)
        successes += episode.success
    writer.close({"task": "place"})
    ok = successes == len(seeds)
    (folder / "run.json").write_text(json.dumps(
        {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.place_demos",
                     *(argv if argv is not None else sys.argv[1:])],
         "seeds": [seeds[0], seeds[-1]], "n": len(seeds), "successes": successes, "seconds": time.time() - started,
         "passed": ok}, indent=2) + "\n")
    print(f"{'PASS' if ok else 'FAIL'}: {successes}/{len(seeds)} demonstrations placed the cube; written to {folder}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
