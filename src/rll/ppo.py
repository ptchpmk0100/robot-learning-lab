"""H1: PPO in plain torch (clipped surrogate, GAE, Gaussian policy with a state-independent log-std), CPU only, no
dependency beyond torch and numpy.

`train` works on any environment with `obs_size`, `act_size`, `reset(seed) -> obs` and
`step(action) -> (obs, reward, terminated, truncated, info)`; `info["success"]` is only read for the log. A truncated episode
is bootstrapped with the value of the state it ended in; a terminated one is not."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def compute_gae(rewards, values, next_values, terminated, episode_end, gamma: float, lam: float):
    """Generalised advantage estimation over arrays of shape (T, N) (T steps of N environments).
    `next_values[t]` is the value of the state reached at step t (the last state of an episode that ended there, not the
    reset state); `terminated` cuts the bootstrap, `episode_end` (terminated or truncated) cuts the carry to the next step.
    Returns (advantages, returns), returns = advantages + values."""
    rewards, values, next_values = (np.asarray(x, float) for x in (rewards, values, next_values))
    terminated, episode_end = np.asarray(terminated, bool), np.asarray(episode_end, bool)
    adv = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1:])
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * next_values[t] * (~terminated[t]) - values[t]
        carry = delta + gamma * lam * (~episode_end[t]) * carry
        adv[t] = carry
    return adv, adv + values


def ppo_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, advantages: torch.Tensor, clip: float) -> torch.Tensor:
    """The clipped surrogate objective, as a loss to minimise."""
    ratio = torch.exp(logp_new - logp_old)
    return -torch.min(ratio * advantages, torch.clamp(ratio, 1 - clip, 1 + clip) * advantages).mean()


def _mlp(inp: int, out: int, hidden: int, final_gain: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, np.sqrt(2))
            nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(net[-1].weight, final_gain)
    return net


class ActorCritic(nn.Module):
    def __init__(self, obs_size: int, act_size: int, hidden: int = 64, init_log_std: float = -0.5) -> None:
        super().__init__()
        self.actor = _mlp(obs_size, act_size, hidden, 0.01)
        self.critic = _mlp(obs_size, 1, hidden, 1.0)
        self.log_std = nn.Parameter(torch.full((act_size,), float(init_log_std)))

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def _dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp())

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """(action, log-probability of that action, value). The action is not clipped here; the env clips it."""
        dist = self._dist(obs)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), self.value(obs)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        dist = self._dist(obs)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.value(obs)


@dataclass(frozen=True)
class PPOConfig:
    n_envs: int = 8
    n_steps: int = 128              # per environment and update
    epochs: int = 10
    minibatch: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5


def train(make_env: Callable[[], object], episode_seeds: Sequence[int], total_steps: int, cfg: PPOConfig = PPOConfig(),
          *, seed: int = 0, net: ActorCritic | None = None, log: Callable[[dict], None] | None = None) -> ActorCritic:
    """Train for about `total_steps` environment steps. Episode seeds are drawn from `episode_seeds` by a generator that
    only `seed` determines, and the network starts from `seed` too, so a run repeats."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    envs = [make_env() for _ in range(cfg.n_envs)]
    net = ActorCritic(envs[0].obs_size, envs[0].act_size) if net is None else net
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)
    next_seed = lambda: int(episode_seeds[rng.integers(len(episode_seeds))])
    obs = np.stack([env.reset(next_seed()) for env in envs])
    T, N, D = cfg.n_steps, cfg.n_envs, envs[0].obs_size
    updates = max(1, round(total_steps / (T * N)))
    for update in range(updates):
        b_obs, b_next = np.zeros((T, N, D)), np.zeros((T, N, D))
        b_act = np.zeros((T, N, envs[0].act_size))
        b_logp, b_val, b_rew = np.zeros((T, N)), np.zeros((T, N)), np.zeros((T, N))
        b_term, b_end = np.zeros((T, N), bool), np.zeros((T, N), bool)
        finished, successes = 0, 0
        for t in range(T):
            with torch.no_grad():
                action, logp, value = net.act(torch.as_tensor(obs, dtype=torch.float32))
            action = action.numpy().astype(float)
            b_obs[t], b_act[t], b_logp[t], b_val[t] = obs, action, logp.numpy(), value.numpy()
            for i, env in enumerate(envs):
                o, r, terminated, truncated, info = env.step(action[i])
                b_rew[t, i], b_term[t, i], b_end[t, i], b_next[t, i] = r, terminated, terminated or truncated, o
                if terminated or truncated:
                    finished += 1
                    successes += bool(info.get("success", False))
                    o = env.reset(next_seed())
                obs[i] = o
        with torch.no_grad():
            next_values = net.value(torch.as_tensor(b_next, dtype=torch.float32)).numpy()
        adv, ret = compute_gae(b_rew, b_val, next_values, b_term, b_end, cfg.gamma, cfg.lam)
        flat = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), dtype=torch.float32)
        f_obs, f_act, f_logp, f_adv, f_ret = flat(b_obs), flat(b_act), flat(b_logp), flat(adv), flat(ret)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        for _ in range(cfg.epochs):
            order = torch.randperm(T * N)
            for start in range(0, T * N, cfg.minibatch):
                idx = order[start:start + cfg.minibatch]
                logp_new, entropy, value = net.evaluate(f_obs[idx], f_act[idx])
                loss = (ppo_loss(logp_new, f_logp[idx], f_adv[idx], cfg.clip)
                        + cfg.vf_coef * ((value - f_ret[idx]) ** 2).mean() - cfg.ent_coef * entropy.mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()
        if log is not None:
            log({"update": update + 1, "steps": (update + 1) * T * N, "episodes": finished,
                 "train_success": successes / finished if finished else None, "mean_reward": float(b_rew.mean()),
                 "log_std": float(net.log_std.detach().mean())})
    return net
