"""Seed blocks of the stress suite. Existing blocks (teleop_il): demos and training below 10000, held-out v1
10000-10099, development v1 20000-20099. The blocks below are new and share nothing with them or each other."""
DEV_V2: tuple[int, ...] = tuple(range(40_000, 40_100))        # every gate and null check of the suite
HELD_OUT_V2: tuple[int, ...] = tuple(range(30_000, 30_100))   # named checkpoints only (ticket 30); never scored here
CONDITION_COPY_SEEDS: tuple[int, ...] = tuple(range(2_000, 3_000))   # copies under conditions (B2); below 10000, training only
RECOVERY_COPY_SEEDS: tuple[int, ...] = tuple(range(3_000, 4_000))    # recovery copies (B2); the old copies used 1000-1999
ESTIMATOR_TUNE_SEEDS: tuple[int, ...] = tuple(range(4_000, 4_100))   # E1: where the camera estimator's settings are chosen; below 10000
PLACE_DEMO_SEEDS: tuple[int, ...] = tuple(range(5_000, 5_100))   # G1: scripted-expert place demos and expert tuning; below 10000
REACH_TRAIN_SEEDS: tuple[int, ...] = tuple(range(6_000, 7_000))   # H1: episode seeds (targets) of PPO training; below 10000
