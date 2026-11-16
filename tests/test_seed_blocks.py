"""S2: the new seed blocks share nothing with the blocks that already have a meaning."""
from teleop_il.evaluation import DEV_SEEDS, HELD_OUT_SEEDS

from rll.seeds import DEV_V2, HELD_OUT_V2


def test_dev_v2_is_the_declared_block_of_100():
    assert DEV_V2 == tuple(range(40_000, 40_100))


def test_held_out_v2_is_the_declared_block_of_100():
    assert HELD_OUT_V2 == tuple(range(30_000, 30_100))


def test_the_new_blocks_share_nothing_with_any_existing_block_or_each_other():
    training_and_demos = set(range(0, 10_000))
    others = [training_and_demos, set(HELD_OUT_SEEDS), set(DEV_SEEDS)]
    for block in (set(DEV_V2), set(HELD_OUT_V2)):
        for other in others:
            assert block.isdisjoint(other)
    assert set(DEV_V2).isdisjoint(HELD_OUT_V2)
