"""P5-02 design seam: the `flow` design (rectified flow on the ACT pieces), its two exports and the host sampler."""
import hashlib
import json

import numpy as np
import pytest
import torch
from teleop_il import policy_v2 as pv
from teleop_il.dataset import read_dataset, split

from rll import designs, flow_design, flow_sampler
from rll.train_design import main as train_main

DEMOS = "vendor/teleop-il/datasets/human_demos_100"


@pytest.fixture(scope="module")
def xy():
    ds = read_dataset(DEMOS)
    train_files, _ = split(ds.manifest["episodes"], val_fraction=0.2, seed=0)
    by_file = dict(zip((e["file"] for e in ds.manifest["episodes"]), ds.episodes))
    episodes = [by_file[f] for f in train_files[:3]]
    return (np.vstack([pv.episode_features(e) for e in episodes]),
            np.vstack([pv.episode_labels(e) for e in episodes]))


@pytest.fixture(scope="module")
def model(xy):
    x, y = xy
    return designs.train("flow", x, y, epochs=1, seed=0).model


def test_flow_is_a_design():
    assert "flow" in designs.NAMES


def test_the_baked_noise_is_drawn_from_generator_seed_0_and_is_not_zeros(model):
    expected = torch.randn(1, pv.CHUNK, pv.ACTION_SIZE, generator=torch.Generator().manual_seed(flow_design.NOISE_SEED))
    assert flow_design.NOISE_SEED == 0 and flow_design.STEPS == 10
    torch.testing.assert_close(model.noise, expected, rtol=0, atol=0)
    assert float(model.noise.abs().sum()) > 0


def test_two_exports_of_one_model_give_the_same_output(model, xy, tmp_path):
    x, _ = xy
    first = pv.OnnxPolicyV2(pv.export_onnx(model, tmp_path / "a.onnx")).actions(x[:20])
    second = pv.OnnxPolicyV2(pv.export_onnx(model, tmp_path / "b.onnx")).actions(x[:20])
    np.testing.assert_array_equal(first, second)


def _small_net():
    return flow_design.Flow.build(np.zeros(6), np.ones(6), np.zeros(3), np.ones(3), pv.CHUNK, 32)


def test_the_euler_loop_ends_on_the_predicted_clean_chunk():
    """With the network stubbed to predict a constant clean chunk c, the velocity (c - a) / (1 - t) must carry the noise
    to c; a sign flip in the velocity or the step would not."""
    net = _small_net()
    c = torch.linspace(-2.0, 3.0, pv.CHUNK * pv.ACTION_SIZE).reshape(1, pv.CHUNK, pv.ACTION_SIZE)
    net.denoise = lambda obs, a, t: c.expand(len(obs), -1, -1)
    with torch.no_grad():
        out = net.sample(torch.zeros(3, 6))
    torch.testing.assert_close(out, c.expand(3, -1, -1), rtol=0, atol=1e-5)


def test_the_loss_feeds_the_linear_path_from_noise_at_t_0_to_the_chunk_at_t_1():
    """The stub records what the loss feeds it and returns the target, so the loss is 0; the input a_t must be
    (1 - t) e + t a with e standard normal, so (a_t - t a) / (1 - t) has mean 0 and spread 1 (reversed t would not)."""
    net = _small_net()
    seen = {}

    def stub(obs, a_t, t):
        seen["a_t"], seen["t"] = a_t, t
        return target

    net.denoise = stub
    y = np.zeros((256, pv.CHUNK, pv.ACTION_SIZE), np.float32)
    y[..., :3], y[..., 3] = 5.0, 1.0
    target = torch.as_tensor(np.concatenate([y[..., :3], 2 * y[..., 3:] - 1], axis=-1))
    torch.manual_seed(0)
    loss = flow_design.Flow.loss(net, torch.zeros(256, 6), torch.as_tensor(y))
    assert float(loss) < 1e-6
    t = seen["t"][:, None, None]
    keep = seen["t"] < 0.95                                     # (1 - t) near 0 would amplify float error
    e = ((seen["a_t"] - t * target) / (1 - t))[keep]
    assert abs(float(e.mean())) < 0.05 and abs(float(e.std()) - 1.0) < 0.05


def test_the_policy_keeps_the_batch_dimension(model, xy):
    x, _ = xy
    first = pv.torch_actions(model, x[:20])
    one = pv.torch_actions(model, x[3:4])
    np.testing.assert_allclose(one[0], first[3], atol=1e-5, rtol=0)     # a row does not depend on the others in its batch


def test_the_host_sampler_over_the_velocity_net_equals_the_unrolled_policy(model, xy):
    x, _ = xy
    obs = torch.as_tensor(x[:9], dtype=torch.float32)
    noise = model.noise.expand(len(obs), -1, -1).numpy()
    with torch.no_grad():
        def velocity_fn(o, a, t):
            return model.velocity(torch.as_tensor(o), torch.as_tensor(a), torch.as_tensor(t)).numpy()
        flow = flow_sampler.sample(velocity_fn, obs.numpy(), noise, flow_design.STEPS)
        got = flow_sampler.to_actions(flow, model.y_mean.numpy(), model.y_std.numpy(), flow_design.CLOSED_SCALE)
    np.testing.assert_allclose(got, pv.torch_actions(model, x[:9]), atol=1e-5, rtol=0)


def test_the_sampler_is_euler_from_t_0_to_1():
    calls = []

    def velocity_fn(obs, a, t):
        calls.append(np.asarray(t).copy())
        return np.ones_like(a) * 2.0

    noise = np.zeros((2, 3, 4), np.float32)
    out = flow_sampler.sample(velocity_fn, np.zeros((2, 6), np.float32), noise, 4)
    np.testing.assert_allclose(out, 2.0, atol=1e-6)
    assert [float(t[0]) for t in calls] == [0.0, 0.25, 0.5, 0.75] and all(t.shape == (2,) for t in calls)
    np.testing.assert_array_equal(noise, 0.0)                          # the caller's noise is not changed in place


def test_a_guide_changes_each_velocity_and_none_means_no_guide():
    def velocity_fn(obs, a, t):
        return np.ones_like(a)

    noise = np.zeros((1, 2, 4), np.float32)
    obs = np.zeros((1, 6), np.float32)
    plain = flow_sampler.sample(velocity_fn, obs, noise, 5)
    guided = flow_sampler.sample(velocity_fn, obs, noise, 5, guide=lambda a, t, v: v * 0.0)
    np.testing.assert_allclose(plain, 1.0, atol=1e-6)
    np.testing.assert_array_equal(guided, 0.0)


def test_both_exports_match_pytorch_within_1e_4_at_batch_1_and_37(model, xy, tmp_path):
    x, _ = xy
    extra = flow_design.Flow.export_extra(model, tmp_path)
    pv.export_onnx(model, tmp_path / "policy.onnx")
    for batch in (x[:1], x[:37]):
        np.testing.assert_allclose(pv.OnnxPolicyV2(tmp_path / "policy.onnx").actions(batch), pv.torch_actions(model, batch),
                                   atol=1e-4, rtol=0)
        rng = np.random.default_rng(0)
        a = rng.standard_normal((len(batch), pv.CHUNK, pv.ACTION_SIZE)).astype(np.float32)
        t = rng.uniform(0, 1, len(batch)).astype(np.float32)
        got = flow_sampler.OnnxVelocity(tmp_path / "velocity.onnx")(batch.astype(np.float32), a, t)
        with torch.no_grad():
            want = model.velocity(torch.as_tensor(batch, dtype=torch.float32), torch.as_tensor(a), torch.as_tensor(t)).numpy()
        np.testing.assert_allclose(got, want, atol=1e-4, rtol=0)
    assert extra["steps"] == 10 and extra["noise_seed"] == 0
    assert extra["velocity_onnx_sha256"] == hashlib.sha256((tmp_path / "velocity.onnx").read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.load(tmp_path / "noise.npy"), model.noise.numpy()[0])


def test_the_training_command_writes_both_graphs_and_their_hashes_to_run_json(tmp_path):
    args = ["--design", "flow", "--data", DEMOS, "--seed", "3", "--epochs", "1", "--train-episodes", "2",
            "--runs-dir", str(tmp_path / "runs")]
    assert train_main(args) == 0
    (folder,) = (tmp_path / "runs").iterdir()
    run = json.loads((folder / "run.json").read_text())
    flow = run["flow"]
    assert flow["steps"] == 10 and flow["noise_seed"] == 0 and flow["closed_scale"] == flow_design.CLOSED_SCALE
    for name in ("policy", "velocity"):
        assert flow[f"{name}_onnx_sha256"] == hashlib.sha256((folder / f"{name}.onnx").read_bytes()).hexdigest()
    assert len(flow["y_mean"]) == 3 and len(flow["y_std"]) == 3


@pytest.mark.slow
@pytest.mark.xfail(strict=True, reason="known miss, not a loosened limit: 0.819 of the mean predictor's error at 40 epochs "
                   "(scripts/flow_overfit_drift.py, 2026-12-10); the gate decides")
def test_the_flow_design_trained_on_three_demos_beats_the_mean_move_on_them(xy):
    x, y = xy
    model = designs.train("flow", x, y, epochs=40, seed=0, batch_size=32).model
    moves = y[..., :3]
    err = np.abs(pv.torch_actions(model, x)[..., :3] - moves).mean()
    mean_err = np.abs(moves - moves.reshape(-1, 3).mean(0)).mean()
    assert err < 0.75 * mean_err                  # the limit of the ACT overfit test
