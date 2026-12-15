"""Seed blocks of the stress suite. Existing blocks (teleop_il): demos and training below 10000, held-out v1
10000-10099, development v1 20000-20099. The blocks below are new and share nothing with them or each other."""
DEV_V2: tuple[int, ...] = tuple(range(40_000, 40_100))        # every gate and null check of the suite
HELD_OUT_V2: tuple[int, ...] = tuple(range(30_000, 30_100))   # named checkpoints only (ticket 30); never scored here
CONDITION_COPY_SEEDS: tuple[int, ...] = tuple(range(2_000, 3_000))   # copies under conditions (B2); below 10000, training only
RECOVERY_COPY_SEEDS: tuple[int, ...] = tuple(range(3_000, 4_000))    # recovery copies (B2); the old copies used 1000-1999
ESTIMATOR_TUNE_SEEDS: tuple[int, ...] = tuple(range(4_000, 4_100))   # E1: where the camera estimator's settings are chosen; below 10000
HUMAN_SORT_SEEDS: tuple[int, ...] = tuple(range(4_100, 4_200))  # human sorting demonstrations
HUMAN_SORT_MORE_SEEDS: tuple[int, ...] = tuple(range(4_200, 4_300))  # second human block: the first had no right-tray seed left
PLACE_DEMO_SEEDS: tuple[int, ...] = tuple(range(5_000, 5_100))   # G1: scripted-expert place demos and expert tuning; below 10000
NOISY_SORT_DEMO_SEEDS: tuple[int, ...] = tuple(range(5_100, 5_400))  # sorting demonstrations with action noise
NOISY_SORT_DEMO_SPARE_SEEDS: tuple[int, ...] = tuple(range(5_400, 5_600))  # replace failed noisy attempts
LOWNOISE_SORT_DEMO_SEEDS: tuple[int, ...] = tuple(range(5_600, 6_000))  # sorting demonstrations with 2 mm action noise, first-try only
REACH_TRAIN_SEEDS: tuple[int, ...] = tuple(range(6_000, 7_000))   # H1: episode seeds (targets) of PPO training; below 10000
SAFETY_TUNE_SEEDS: tuple[int, ...] = tuple(range(7_000, 7_100))     # J1: where the safety-filter margins are chosen
P5_TUNE_SEEDS: tuple[int, ...] = tuple(range(8_000, 8_100))         # P5: execution horizon, ensemble weight and RTC limit
STACK_DEMO_SEEDS: tuple[int, ...] = tuple(range(9_000, 9_100))      # G2: stack expert tuning and demos
MONITOR_TUNE_SEEDS: tuple[int, ...] = tuple(range(9_100, 9_200))    # J2: where the failure-monitor threshold is chosen
BARRIER_TUNE_SEEDS: tuple[int, ...] = tuple(range(9_200, 9_300))    # J4: where the barrier gain is chosen
ACT_HORIZON_TUNE_SEEDS: tuple[int, ...] = tuple(range(9_300, 9_400))   # S1: where ACT's actions per prediction is chosen
HELD_OUT_V3: tuple[int, ...] = tuple(range(50_000, 50_100))         # P5 checkpoint, one configuration, once
SORT_DEMO_SEEDS: tuple[int, ...] = tuple(range(9_400, 9_900))       # sorting workcell demonstrations
SORT_TUNE_SEEDS: tuple[int, ...] = tuple(range(9_900, 10_000))      # sorting expert and margin choices
SORT_DEV_SEEDS: tuple[int, ...] = tuple(range(60_000, 60_100))      # sorting gates and null checks
SORT_HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(70_000, 70_100)) # sorting checkpoint only
VIDEO_SORT_SEEDS: tuple[int, ...] = tuple(range(80_000, 80_020))    # clips of the sorting video: fixed before any render, never used to choose or score
