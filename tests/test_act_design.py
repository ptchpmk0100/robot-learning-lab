from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from rll.act_design import KL_WEIGHT, LATENT, Act, ActNet


@pytest.fixture
def act_batch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = Act.build(
            torch.arange(6.0), torch.full((6,), 2.0),
            torch.tensor([0.1, -0.2, 0.3]), torch.tensor([0.2, 0.5, 0.8]),
            chunk=3, hidden=8,
        )
        obs = torch.arange(6.0).expand(2, -1).clone()
        moves = torch.linspace(-0.2, 0.4, 18).reshape(2, 3, 3)
        closed = torch.tensor([[[0.0], [1.0], [0.0]], [[1.0], [0.0], [1.0]]])
        yield model, obs, torch.cat([moves, closed], dim=-1)


def test_forward_denormalizes_xyz_and_preserves_the_closed_logit(act_batch):
    model, obs, _ = act_batch
    with torch.no_grad():
        normalized = model.normalized(obs)
        raw = model(obs)

    torch.testing.assert_close(raw[..., :3], normalized[..., :3] * model.y_std + model.y_mean)
    torch.testing.assert_close(raw[..., 3], normalized[..., 3])


def test_normalized_takes_raw_observations_and_applies_the_stored_input_statistics(act_batch):
    model, obs, _ = act_batch
    raw = obs + torch.tensor([1.0, -2.0, 3.0, -4.0, 5.0, -6.0])
    unit_stats = deepcopy(model)
    with torch.no_grad():
        unit_stats.x_mean.zero_()
        unit_stats.x_std.fill_(1)
        expected = unit_stats.normalized((raw - model.x_mean) / model.x_std)
        actual = model.normalized(raw)

    torch.testing.assert_close(actual, expected)


def test_training_pass_conditions_the_posterior_on_the_true_chunk_and_samples_from_it(act_batch):
    model, obs, _ = act_batch
    target = torch.stack([torch.zeros(3, 4), torch.ones(3, 4)])
    with torch.no_grad():
        first, mu, logvar = model.training_pass(obs, target)
        second, second_mu, second_logvar = model.training_pass(obs, target)

    assert first.shape == target.shape
    assert mu.shape == logvar.shape == (len(obs), LATENT)
    assert not torch.allclose(mu[0], mu[1])
    torch.testing.assert_close(mu, second_mu)
    torch.testing.assert_close(logvar, second_logvar)
    assert not torch.allclose(first, second)


def test_loss_combines_normalized_move_error_closed_logit_loss_and_weighted_kl(act_batch):
    model, obs, labels = act_batch
    target_moves = (labels[..., :3] - model.y_mean) / model.y_std
    target = torch.cat([target_moves, labels[..., 3:]], dim=-1)
    with torch.random.fork_rng(devices=[]):
        prediction, mu, logvar = model.training_pass(obs, target)
    assert KL_WEIGHT == 10.0
    posterior = torch.distributions.Normal(mu, (logvar / 2).exp())
    prior = torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(mu))
    expected = (
        F.l1_loss(prediction[..., :3], target_moves)
        + F.binary_cross_entropy_with_logits(prediction[..., 3], labels[..., 3])
        + 10.0 * torch.distributions.kl_divergence(posterior, prior).sum(dim=-1).mean()
    )
    torch.testing.assert_close(Act.loss(model, obs, labels), expected)


def test_training_refuses_a_target_with_the_wrong_chunk_length(act_batch):
    model, obs, labels = act_batch
    with pytest.raises(RuntimeError, match="size of tensor"):
        model.training_pass(obs, labels[:, :-1])


def test_network_refuses_a_width_that_cannot_be_split_across_attention_heads():
    with pytest.raises(AssertionError, match="embed_dim must be divisible by num_heads"):
        ActNet(torch.zeros(6), torch.ones(6), torch.zeros(3), torch.ones(3), chunk=3, d_model=7)
