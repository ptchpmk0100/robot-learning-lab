"""H1 seam 5: the hand-written PPO pieces, checked against hand calculations."""
import numpy as np
import torch

from rll.ppo import ActorCritic, compute_gae, ppo_loss


def _gae(rewards, values, next_values, terminated, episode_end, gamma=1.0, lam=1.0):
    col = lambda x, dt: np.array(x, dt).reshape(-1, 1)
    return compute_gae(col(rewards, float), col(values, float), col(next_values, float), col(terminated, bool),
                       col(episode_end, bool), gamma, lam)


def test_gae_with_gamma_and_lambda_one_is_the_sum_of_the_rewards_to_the_end_minus_the_value():
    adv, ret = _gae([1, 2], [0, 0], [0, 0], [False, True], [False, True])
    assert np.allclose(adv.ravel(), [3, 2]) and np.allclose(ret.ravel(), [3, 2])


def test_gae_bootstraps_a_truncated_episode_but_not_a_terminated_one():
    # step 1 ends the episode by truncation: the value of the state after it (10) is added; by termination it is not
    truncated, _ = _gae([1, 2], [0, 0], [0, 10], [False, False], [False, True])
    terminated, _ = _gae([1, 2], [0, 0], [0, 10], [False, True], [False, True])
    assert np.allclose(truncated.ravel(), [13, 12])
    assert np.allclose(terminated.ravel(), [3, 2])


def test_gae_does_not_carry_advantage_across_an_episode_boundary():
    adv, _ = _gae([1, 5, 7], [0, 0, 0], [0, 0, 0], [True, False, True], [True, False, True])
    assert np.allclose(adv.ravel(), [1, 12, 7])


def test_gae_discounts_with_gamma_and_lambda():
    # delta = [1 + 0.5*2 - 0, 2 + 0.5*0 - 2] = [2, 0]; adv0 = 2 + 0.5*0.5*0 = 2 ; adv1 = 0
    adv, ret = _gae([1, 2], [0, 2], [2, 0], [False, True], [False, True], gamma=0.5, lam=0.5)
    assert np.allclose(adv.ravel(), [2, 0]) and np.allclose(ret.ravel(), [2, 2])
    # with a longer tail the lambda term shows: delta = [1, 1, 1], gamma*lambda = 0.25 -> adv = [1.3125, 1.25, 1]
    adv, _ = _gae([1, 1, 1], [0, 0, 0], [0, 0, 0], [False, False, True], [False, False, True], gamma=0.5, lam=0.5)
    assert np.allclose(adv.ravel(), [1.3125, 1.25, 1.0])


def test_gae_handles_several_environments_independently():
    r = np.array([[1.0, 10.0], [2.0, 20.0]])
    z = np.zeros_like(r)
    done = np.array([[False, False], [True, True]])
    adv, _ = compute_gae(r, z, z, done, done, 1.0, 1.0)
    assert np.allclose(adv, [[3, 30], [2, 20]])


def test_the_clipped_loss_has_no_gradient_when_the_ratio_is_already_past_the_clip_with_a_positive_advantage():
    logp_old = torch.zeros(4)
    logp_new = torch.full((4,), 1.0, requires_grad=True)             # ratio e^1 = 2.7 > 1.2
    adv = torch.ones(4)
    loss = ppo_loss(logp_new, logp_old, adv, clip=0.2)
    loss.backward()
    assert torch.isclose(loss, torch.tensor(-1.2))
    assert torch.all(logp_new.grad == 0)


def test_the_clipped_loss_keeps_the_gradient_when_the_ratio_moves_the_wrong_way():
    logp_old = torch.zeros(4)
    logp_new = torch.full((4,), -1.0, requires_grad=True)            # ratio 0.37 < 1, advantage positive: not clipped
    loss = ppo_loss(logp_new, logp_old, torch.ones(4), clip=0.2)
    loss.backward()
    assert torch.isclose(loss, -torch.exp(torch.tensor(-1.0)))
    assert torch.all(logp_new.grad != 0)


def test_the_actor_critic_shapes_and_the_deterministic_action_is_the_mean():
    torch.manual_seed(0)
    net = ActorCritic(12, 5)
    obs = torch.zeros(3, 12)
    action, logp, value = net.act(obs)
    assert action.shape == (3, 5) and logp.shape == (3,) and value.shape == (3,)
    mean = net.act(obs, deterministic=True)[0]
    assert torch.equal(mean, net.mean(obs))
    logp_again, entropy, value_again = net.evaluate(obs, action)
    assert torch.allclose(logp_again, logp, atol=1e-5) and torch.allclose(value_again, value)
    assert entropy.shape == (3,)


class _ToyEnv:
    """One-step episodes: the best action equals the observation. A PPO that works learns it in a few thousand steps."""
    obs_size, act_size = 2, 1

    def __init__(self):
        self._x = np.zeros(2)

    def reset(self, seed):
        self._x = np.random.default_rng(seed).uniform(-1, 1, 2)
        return self._x.copy()

    def step(self, action):
        reward = -float((np.clip(action[0], -2, 2) - self._x[0]) ** 2)
        return self._x.copy(), reward, False, True, {"success": reward > -0.01}


def test_ppo_learns_a_toy_problem_and_the_run_repeats():
    from rll.ppo import PPOConfig, train
    cfg = PPOConfig(n_envs=4, n_steps=32, minibatch=64, epochs=5)
    net = train(_ToyEnv, list(range(100)), 20_000, cfg, seed=3)
    x = torch.tensor([[-0.8, 0.0], [0.0, 0.3], [0.6, -0.5]])
    prediction = net.act(x, deterministic=True)[0].squeeze(-1).detach()
    assert torch.allclose(prediction, x[:, 0], atol=0.2), prediction
    again = train(_ToyEnv, list(range(100)), 20_000, cfg, seed=3)
    assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), again.state_dict().values()))
