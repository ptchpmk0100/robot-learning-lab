"""Seed blocks of the stress suite. Existing blocks (teleop_il): demos and training below 10000, held-out v1
10000-10099, development v1 20000-20099. These two are new and share nothing with them."""
DEV_V2: tuple[int, ...] = tuple(range(40_000, 40_100))        # every gate and null check of the suite
HELD_OUT_V2: tuple[int, ...] = tuple(range(30_000, 30_100))   # named checkpoints only (ticket 30); never scored here
