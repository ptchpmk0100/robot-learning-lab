"""`python -m rll.train_reach --seed N [--steps 1000000]`: trains the PPO reach policy (12 observation values, 5 delta
actions) on episode seeds 6000-6999 and writes policy.pt, run.json and train_log.jsonl to a NEW folder under runs/. Scoring
is `rll.reach_scores`; this command trains only. The training log's success rate is the policy's own behaviour while it
still explores: a measurement of progress, never a result."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import torch

from rll.ppo import PPOConfig, train
from rll.reach_gym import (
    ACT_SIZE,
    ACTION_PENALTY,
    DIST_SCALE,
    OBS_SIZE,
    SUCCESS_BONUS,
    ReachGym,
)
from rll.run_folder import new_run_folder
from rll.seeds import REACH_TRAIN_SEEDS


def parser() -> argparse.ArgumentParser:
    d = PPOConfig()
    p = argparse.ArgumentParser(prog="rll.train_reach", description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1_000_000, help="environment steps in total (default 1000000)")
    p.add_argument("--n-envs", type=int, default=d.n_envs)
    p.add_argument("--n-steps", type=int, default=d.n_steps, help="steps per environment and update")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--minibatch", type=int, default=d.minibatch)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--ent-coef", type=float, default=d.ent_coef)
    p.add_argument("--dist-scale", type=float, default=DIST_SCALE)
    p.add_argument("--action-penalty", type=float, default=ACTION_PENALTY)
    p.add_argument("--success-bonus", type=float, default=SUCCESS_BONUS)
    p.add_argument("--runs-dir", default="runs")
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    torch.set_num_threads(1)
    cfg = PPOConfig(n_envs=args.n_envs, n_steps=args.n_steps, epochs=args.epochs, minibatch=args.minibatch, lr=args.lr,
                    ent_coef=args.ent_coef)
    reward = {"dist_scale": args.dist_scale, "action_penalty": args.action_penalty, "success_bonus": args.success_bonus}
    folder = new_run_folder(Path(args.runs_dir), "reach-policy")
    started = time.time()
    log_file = (folder / "train_log.jsonl").open("w")

    def log(row: dict) -> None:
        log_file.write(json.dumps(row) + "\n")
        log_file.flush()
        if row["update"] % 20 == 0:
            rate = row["train_success"]
            print(f"update {row['update']} steps {row['steps']} train success "
                  f"{'-' if rate is None else f'{rate:.2f}'} {time.time() - started:.0f} s", file=sys.stderr, flush=True)

    try:
        net = train(lambda: ReachGym(**reward), REACH_TRAIN_SEEDS, args.steps, cfg, seed=args.seed, log=log)
    finally:
        log_file.close()
    seconds = time.time() - started
    torch.save(net.state_dict(), folder / "policy.pt")
    run = {"command": ["env", "-u", "PYTHONPATH", "uv", "run", "python", "-m", "rll.train_reach",
                       *(argv if argv is not None else sys.argv[1:])],
           "seed": args.seed, "steps": args.steps, "config": dataclasses.asdict(cfg), "reward": reward,
           "obs_size": OBS_SIZE, "act_size": ACT_SIZE,
           "episode_seed_block": [REACH_TRAIN_SEEDS[0], REACH_TRAIN_SEEDS[-1]],
           "parameters": int(sum(p.numel() for p in net.parameters())), "seconds": seconds}
    (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(f"trained seed {args.seed}, {args.steps} steps, in {seconds:.0f} s; written to {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
