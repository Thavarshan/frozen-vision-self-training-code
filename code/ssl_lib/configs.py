"""Experiment configuration: hyperparameters, ablations, tier matrices.

Constants in this module are the single source of truth consumed by the CLI,
matrix validation, and scientific protocol. Do not modify registered defaults
as an incidental part of a code-quality change.
"""

from collections.abc import Iterator
from typing import TypeAlias

from .types import BackboneName, ConfigName, DatasetName, TrainingConfig

DEFAULTS: TrainingConfig = dict(
    epochs=400,
    batch_size=64,
    lr=3e-4,
    weight_decay=1e-4,
    lr_min=1e-6,
    threshold_start=0.50,
    threshold_end=0.98,
    ema_decay=0.9995,
    temperature=0.5,
    label_smoothing=0.1,
    lambda_u=2.5,
    grad_clip_norm=1.0,
    eval_every=2,
    min_steps_per_epoch=25,
    unlabeled_batch_size=64,
)


def get_ablation_configs() -> dict[ConfigName, TrainingConfig]:
    """Return the registered training variants as override dictionaries.

    Returns:
        Mapping from a stable configuration name to its parameter overrides.

    Notes:
        ``supervised_only`` disables the consistency loss; each other entry
        isolates a named ablation while retaining the remaining defaults.
    """
    return {
        "full": {},
        "supervised_only": {"lambda_u": 0.0},
        "fixed_threshold": {"fixed_threshold": 0.95},
        "no_ema": {"use_ema": False},
        "no_calibration": {"use_calibration": False},
        "linear_probe": {"lambda_u": 0.0, "linear_probe": True},
        # EMA teacher + confidence gate only: no schedule, no sharpening
        "ema_only": {"fixed_threshold": 0.95, "use_calibration": False},
    }


HEADLINE_SEEDS: list[int] = [42, 123, 456, 789, 1011]
SECONDARY_SEEDS: list[int] = [42, 123, 456]

# labels-per-class budgets per dataset
BUDGETS: dict[DatasetName, list[int]] = {
    "cifar10": [4, 25, 100, 400],
    "cifar100": [4, 25, 100],
    "eurosat": [4, 25, 100],
    "cub200": [5, 15],
}

# Tier 2 uses only the lowest and highest budget on CIFAR, lowest elsewhere
TIER2_BUDGETS: dict[DatasetName, list[int]] = {
    "cifar10": [4, 400],
    "cifar100": [4, 100],
    "eurosat": [4],
    "cub200": [5],
}

CONFIGS_PER_CELL: list[ConfigName] = ["full", "supervised_only"]


Cell: TypeAlias = tuple[DatasetName, BackboneName, int, ConfigName, list[int]]


def tier_cells(tier: str) -> Iterator[Cell]:
    """Yield the configured experiment cells for a named compute tier.

    Args:
        tier: ``tier1`` for DINOv2 budgets or ``tier2`` for alternate backbones.

    Returns:
        Iterator that yields every configured cell in stable insertion order.

    Yields:
        Dataset, backbone, per-class budget, config, and its seed list.

    Raises:
        ValueError: If the tier name is not registered.

    Notes:
        Iteration follows insertion order in ``BUDGETS`` and preserves the
        predeclared seed lists used by the original statistical protocol.
    """
    if tier == "tier1":
        for ds, budgets in BUDGETS.items():
            for pc in budgets:
                for config in CONFIGS_PER_CELL:
                    backbone: BackboneName = "dinov2_vitb14"
                    yield ds, backbone, pc, config, HEADLINE_SEEDS
    elif tier == "tier2":
        for ds, budgets in TIER2_BUDGETS.items():
            for pc in budgets:
                backbones: list[BackboneName] = ["clip_vitb16", "dino_vitb16"]
                for backbone in backbones:
                    for config in CONFIGS_PER_CELL:
                        yield ds, backbone, pc, config, SECONDARY_SEEDS
    else:
        raise ValueError(f"Unknown tier: {tier}")
