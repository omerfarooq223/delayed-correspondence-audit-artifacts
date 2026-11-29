"""Partition policy. M1B must not materialize held-out streams."""

from enum import StrEnum


class SeedPartition(StrEnum):
    DEVELOPMENT = "development"
    VALIDATION = "validation"
    HELD_OUT = "held_out"


SEEDS = {
    SeedPartition.DEVELOPMENT: tuple(range(20, 24)),
    SeedPartition.VALIDATION: tuple(range(100, 110)),
    SeedPartition.HELD_OUT: tuple(range(1000, 1020)),
}


def validate_seed(seed: int, partition: SeedPartition) -> None:
    if type(partition) is not SeedPartition:
        raise ValueError("partition must be explicit SeedPartition")
    if partition is SeedPartition.HELD_OUT:
        raise ValueError("held-out generation is disabled at M1B; scientific review is required")
    if type(seed) is not int or seed not in SEEDS[partition]:
        raise ValueError("seed does not belong to the requested partition")
