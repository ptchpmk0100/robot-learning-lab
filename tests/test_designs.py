"""C1 seams S1 and S2: designs behind one interface, and the MLP unchanged by going through it."""
import numpy as np
import pytest
from teleop_il import policy_v2 as pv
from teleop_il.dataset import read_dataset, split

from rll import designs

DEMOS = "vendor/teleop-il/datasets/human_demos_100"


@pytest.fixture(scope="module")
def three_demos():
    ds = read_dataset(DEMOS)
    train_files, _ = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    return [by_file[f] for f in train_files[:3]]


@pytest.fixture(scope="module")
def xy(three_demos):
    return (np.vstack([pv.episode_features(e) for e in three_demos]),
            np.vstack([pv.episode_labels(e) for e in three_demos]))


def test_every_design_maps_a_batch_of_observations_to_a_chunk_of_moves_and_a_closed_logit(xy):
    x, y = xy
    for name in designs.NAMES:
        model = designs.train(name, x, y, epochs=1, seed=0).model
        out = pv.torch_actions(model, x[:5])
        assert out.shape == (5, pv.CHUNK, pv.ACTION_SIZE), name


def test_an_unknown_design_is_refused():
    with pytest.raises(KeyError):
        designs.train("nope", np.zeros((4, 6), np.float32), np.zeros((4, 20, 4), np.float32), epochs=1, seed=0)


def test_the_mlp_through_the_interface_gives_the_output_of_the_foundations_own_training(three_demos, xy):
    x, y = xy
    expected = pv.torch_actions(pv.train(three_demos, epochs=3, seed=7).model, x[:50])
    got = pv.torch_actions(designs.train("mlp", x, y, epochs=3, seed=7).model, x[:50])
    np.testing.assert_allclose(got, expected, atol=1e-6, rtol=0)
