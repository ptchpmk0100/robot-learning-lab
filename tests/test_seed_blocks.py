"""S2: the new seed blocks share nothing with the blocks that already have a meaning."""
from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS

from rll.seeds import DEV_V2, HELD_OUT_V2


def test_dev_v2_is_the_declared_block_of_100():
    assert DEV_V2 == tuple(range(40_000, 40_100))


def test_held_out_v2_is_the_declared_block_of_100():
    assert HELD_OUT_V2 == tuple(range(30_000, 30_100))


def test_the_new_blocks_share_nothing_with_any_existing_block_or_each_other():
    training_and_demos = set(range(10_000))
    others = [training_and_demos, set(HELD_OUT_SEEDS), set(DEV_SEEDS)]
    for block in (set(DEV_V2), set(HELD_OUT_V2)):
        for other in others:
            assert block.isdisjoint(other)
    assert set(DEV_V2).isdisjoint(HELD_OUT_V2)


def test_the_copy_blocks_are_the_declared_blocks_of_1000():
    from rll.seeds import CONDITION_COPY_SEEDS, RECOVERY_COPY_SEEDS
    assert CONDITION_COPY_SEEDS == tuple(range(2_000, 3_000))
    assert RECOVERY_COPY_SEEDS == tuple(range(3_000, 4_000))


def test_the_copy_blocks_share_nothing_with_the_old_copies_the_demos_the_other_blocks_or_each_other():
    from rll.seeds import CONDITION_COPY_SEEDS, RECOVERY_COPY_SEEDS
    old_copies_and_demos = set(range(2_000))            # demos 600-723, practice and trial seeds, copies 1000-1999
    for block in (set(CONDITION_COPY_SEEDS), set(RECOVERY_COPY_SEEDS)):
        for other in (old_copies_and_demos, set(HELD_OUT_SEEDS), set(DEV_SEEDS), set(DEV_V2), set(HELD_OUT_V2)):
            assert block.isdisjoint(other)
    assert set(CONDITION_COPY_SEEDS).isdisjoint(RECOVERY_COPY_SEEDS)
    assert max(RECOVERY_COPY_SEEDS) < 10_000                # training seeds stay below 10000


def test_the_estimator_tuning_block_is_100_training_range_seeds_that_share_nothing_with_any_other_block():
    from rll.seeds import (
        CONDITION_COPY_SEEDS,
        ESTIMATOR_TUNE_SEEDS,
        RECOVERY_COPY_SEEDS,
    )
    assert ESTIMATOR_TUNE_SEEDS == tuple(range(4_000, 4_100))
    assert max(ESTIMATOR_TUNE_SEEDS) < 10_000               # training range: never a held-out or development seed
    used = set(range(2_000)) | set(CONDITION_COPY_SEEDS) | set(RECOVERY_COPY_SEEDS)
    for other in (used, set(HELD_OUT_SEEDS), set(DEV_SEEDS), set(DEV_V2), set(HELD_OUT_V2)):
        assert set(ESTIMATOR_TUNE_SEEDS).isdisjoint(other)


def test_the_place_demo_block_is_100_training_range_seeds_that_share_nothing_with_any_other_block():
    from rll.seeds import (
        CONDITION_COPY_SEEDS,
        ESTIMATOR_TUNE_SEEDS,
        PLACE_DEMO_SEEDS,
        RECOVERY_COPY_SEEDS,
    )
    assert PLACE_DEMO_SEEDS == tuple(range(5_000, 5_100))
    assert max(PLACE_DEMO_SEEDS) < 10_000                   # training range: never a held-out or development seed
    used = set(range(2_000)) | set(CONDITION_COPY_SEEDS) | set(RECOVERY_COPY_SEEDS) | set(ESTIMATOR_TUNE_SEEDS)
    for other in (used, set(HELD_OUT_SEEDS), set(DEV_SEEDS), set(DEV_V2), set(HELD_OUT_V2)):
        assert set(PLACE_DEMO_SEEDS).isdisjoint(other)


def test_the_reach_training_block_is_1000_training_range_seeds_that_share_nothing_with_any_other_block():
    from rll.seeds import (
        CONDITION_COPY_SEEDS,
        ESTIMATOR_TUNE_SEEDS,
        PLACE_DEMO_SEEDS,
        REACH_TRAIN_SEEDS,
        RECOVERY_COPY_SEEDS,
    )
    assert REACH_TRAIN_SEEDS == tuple(range(6_000, 7_000))
    assert max(REACH_TRAIN_SEEDS) < 10_000                  # training range: never a held-out or development seed
    used = (set(range(2_000)) | set(CONDITION_COPY_SEEDS) | set(RECOVERY_COPY_SEEDS) | set(ESTIMATOR_TUNE_SEEDS)
            | set(PLACE_DEMO_SEEDS))
    for other in (used, set(HELD_OUT_SEEDS), set(DEV_SEEDS), set(DEV_V2), set(HELD_OUT_V2)):
        assert set(REACH_TRAIN_SEEDS).isdisjoint(other)


def test_the_blocks_added_on_2026_12_10_are_declared_and_share_nothing_with_any_other_block():
    from rll import seeds
    new = {
        "SAFETY_TUNE_SEEDS": range(7_000, 7_100),
        "P5_TUNE_SEEDS": range(8_000, 8_100),
        "STACK_DEMO_SEEDS": range(9_000, 9_100),
        "MONITOR_TUNE_SEEDS": range(9_100, 9_200),
        "BARRIER_TUNE_SEEDS": range(9_200, 9_300),
        "HELD_OUT_V3": range(50_000, 50_100),
    }
    for name, block in new.items():
        assert getattr(seeds, name) == tuple(block), name
    every_block = [set(v) for k, v in vars(seeds).items() if k.isupper()]
    every_block += [set(range(2_000)), set(HELD_OUT_SEEDS), set(DEV_SEEDS)]
    for i, block in enumerate(every_block):
        for other in every_block[i + 1:]:
            assert block.isdisjoint(other)
    for name in new:
        if name != "HELD_OUT_V3":
            assert max(getattr(seeds, name)) < 10_000, name   # tuning and demo blocks stay in the training range


def test_sort_blocks_share_nothing():
    from rll import seeds
    from rll.seeds import (
        SORT_DEMO_SEEDS,
        SORT_DEV_SEEDS,
        SORT_HELD_OUT_SEEDS,
        SORT_TUNE_SEEDS,
    )

    assert SORT_DEMO_SEEDS == tuple(range(9_400, 9_900))
    assert SORT_TUNE_SEEDS == tuple(range(9_900, 10_000))
    assert SORT_DEV_SEEDS == tuple(range(60_000, 60_100))
    assert SORT_HELD_OUT_SEEDS == tuple(range(70_000, 70_100))
    sort_blocks = [set(SORT_DEMO_SEEDS), set(SORT_TUNE_SEEDS), set(SORT_DEV_SEEDS), set(SORT_HELD_OUT_SEEDS)]
    existing = [set(value) for name, value in vars(seeds).items() if name.isupper() and not name.startswith("SORT_")]
    existing += [set(range(2_000)), set(HELD_OUT_SEEDS), set(DEV_SEEDS)]
    for i, block in enumerate(sort_blocks):
        assert all(block.isdisjoint(other) for other in existing)
        assert all(block.isdisjoint(other) for other in sort_blocks[i + 1:])


def test_human_sort_seeds_are_reserved_and_disjoint():
    from rll import seeds

    block = seeds.HUMAN_SORT_SEEDS
    assert block == tuple(range(4_100, 4_200))
    other_blocks = {name: values for name, values in vars(seeds).items()
                    if name.isupper() and name not in {"HUMAN_SORT_SEEDS", "HUMAN_SORT_MORE_SEEDS"}}
    other_blocks.update(MORE_HUMAN=seeds.HUMAN_SORT_MORE_SEEDS)
    other_blocks.update(FOUNDATION_TRAINING=range(2_000), FOUNDATION_DEV=DEV_SEEDS,
                        FOUNDATION_HELD_OUT=HELD_OUT_SEEDS)
    for name, values in other_blocks.items():
        assert set(block).isdisjoint(values), name


def test_second_human_block_is_reserved_disjoint_and_used_after_the_first():
    from rll import seeds

    assert seeds.HUMAN_SORT_MORE_SEEDS == tuple(range(4_200, 4_300))
    other_blocks = {name: values for name, values in vars(seeds).items()
                    if name.isupper() and name not in {"HUMAN_SORT_MORE_SEEDS", "HUMAN_SORT_SEEDS"}}
    other_blocks.update(FOUNDATION_TRAINING=range(2_000), FOUNDATION_DEV=DEV_SEEDS,
                        FOUNDATION_HELD_OUT=HELD_OUT_SEEDS, FIRST_HUMAN=seeds.HUMAN_SORT_SEEDS)
    for name, values in other_blocks.items():
        assert set(seeds.HUMAN_SORT_MORE_SEEDS).isdisjoint(values), name


def test_noisy_sort_spare_seeds_are_reserved_and_disjoint():
    from rll import seeds

    assert seeds.NOISY_SORT_DEMO_SEEDS == tuple(range(5_100, 5_400))
    name = "NOISY_SORT_DEMO_SPARE_SEEDS"
    block = set(getattr(seeds, name))
    assert block == set(range(5_400, 5_600))
    others = {key: values for key, values in vars(seeds).items() if key.isupper() and key != name}
    others.update(FOUNDATION_TRAINING=range(2_000), FOUNDATION_DEV=DEV_SEEDS,
                  FOUNDATION_HELD_OUT=HELD_OUT_SEEDS)
    for key, values in others.items():
        assert block.isdisjoint(values), key


def test_lownoise_sort_seeds_are_reserved_and_disjoint():
    from rll import seeds

    name = "LOWNOISE_SORT_DEMO_SEEDS"
    block = set(getattr(seeds, name))
    assert block == set(range(5_600, 6_000))
    others = {key: values for key, values in vars(seeds).items() if key.isupper() and key != name}
    others.update(FOUNDATION_TRAINING=range(2_000), FOUNDATION_DEV=DEV_SEEDS,
                  FOUNDATION_HELD_OUT=HELD_OUT_SEEDS)
    for key, values in others.items():
        assert block.isdisjoint(values), key


def test_video_sort_seeds_are_reserved_disjoint_and_never_the_tune_dev_or_held_out_seeds():
    from rll import seeds

    name = "VIDEO_SORT_SEEDS"
    block = set(getattr(seeds, name))
    assert block == set(range(80_000, 80_020))
    others = {key: values for key, values in vars(seeds).items() if key.isupper() and key != name}
    others.update(FOUNDATION_TRAINING=range(2_000), FOUNDATION_DEV=DEV_SEEDS,
                  FOUNDATION_HELD_OUT=HELD_OUT_SEEDS)
    for key, values in others.items():
        assert block.isdisjoint(values), key
    for key in ("SORT_TUNE_SEEDS", "SORT_DEV_SEEDS", "SORT_HELD_OUT_SEEDS"):
        assert block.isdisjoint(getattr(seeds, key)), key
