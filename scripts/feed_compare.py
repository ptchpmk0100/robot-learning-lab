"""Step 2 of the feed check: stored first frame of a training episode against the harness render of the same start.

Prints whether the sentence and state are equal, how far the pixels differ, and the mean absolute error of the policy's first
K actions against the demonstration, fed from each source. Equal predictions mean the closed-loop feed is not the cause of a
failure. Needs the output of `scripts/feed_render_first.py` (same seed as the episode). Run in the LeRobot env:

    env -u PYTHONPATH -u VIRTUAL_ENV uv run --offline --project tools/lerobot_check python scripts/feed_compare.py \
        --checkpoint runs/<train>/<name>-train/checkpoints/<step>/pretrained_model \
        --dataset runs/20261211T134612Z-lerobot-export/dataset --episode 0 --rendered runs/<folder>/first9400.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import frame_check as fc


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--rendered", required=True)
    parser.add_argument("--actions", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        rendered = np.load(args.rendered, allow_pickle=True)
        cams = fc.SORT_CAMERAS
        views = {cams[0]: rendered["front"], cams[1]: rendered["wrist"]}
        r_state, r_sentence = np.asarray(rendered["joint_pos"], dtype=float), str(rendered["sentence"])
        dataset, episodes, sentences, states, actions = fc.load_dataset_arrays(Path(args.dataset))
        found = np.flatnonzero(episodes == args.episode)
        if found.size == 0:
            raise fc.FrameCheckError(f"episode {args.episode} is not in the dataset")
        index = int(found[0])
        stored = fc.load_sample_images(dataset, {index}, cams)[index]
    except (OSError, KeyError, ValueError, fc.FrameCheckError) as error:
        print(f"FAIL: cannot read the inputs: {type(error).__name__}: {error}")
        return 1
    equal_sentence = str(sentences[index]) == r_sentence
    print(f"sentence equal: {equal_sentence} (stored {str(sentences[index])!r}, rendered {r_sentence!r})")
    print(f"state max abs diff: {np.abs(states[index] - r_state).max():.6f}")
    for camera in cams:
        if stored[camera].shape != views[camera].shape:
            print(f"FAIL: {camera} shape differs: stored {stored[camera].shape}, rendered {views[camera].shape}")
            return 1
        diff = np.abs(stored[camera].astype(float) - views[camera].astype(float))
        print(f"{camera}: pixel abs diff mean {diff.mean():.2f} max {diff.max():.0f}")
    _, _, predict, _ = fc.make_policy_predictor(Path(args.checkpoint), "cuda", cams)
    k = args.actions
    from_stored = predict(stored, states[index], sentences[index], k, 0)
    from_render = predict(views, r_state, r_sentence, k, 0)
    truth = actions[index:index + k]
    print(f"mean abs error of the first {k} actions against the demonstration: stored frame {np.abs(from_stored - truth).mean():.4f}, "
          f"rendered frame {np.abs(from_render - truth).mean():.4f}; stored against rendered {np.abs(from_stored - from_render).mean():.4f}")
    return 0 if equal_sentence else 1


if __name__ == "__main__":
    sys.exit(main())
