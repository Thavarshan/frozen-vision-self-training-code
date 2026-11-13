#!/usr/bin/env python3
"""Validate extraction dispatch inputs and emit a safe shard matrix.

This helper is the typed input boundary for the manually dispatched feature
extraction workflow. It converts external strings into registered identifiers
and writes only validated values to GitHub Actions outputs.

Notes:
    The command does not download data, start a model, create a cache, or
    modify repository files. The extraction jobs perform those side effects
    only after the separate compute-confirmation input is true.
"""

import argparse
import json
import re
from pathlib import Path
from typing import TypedDict

from ssl_lib.types import BackboneName, DatasetName

DATASETS: set[DatasetName] = {"cifar10", "cifar100", "eurosat", "cub200"}
BACKBONES: set[BackboneName] = {"dinov2_vitb14", "dino_vitb16", "clip_vitb16"}


class ExtractionOutputs(TypedDict):
    """Describe the validated string values exported to the workflow.

    Notes:
        ``shards`` is a JSON array string for GitHub's ``fromJSON`` function;
        the other values remain strings because workflow outputs are strings.
    """

    shards: str
    shard_count: str
    dataset: DatasetName
    backbone: BackboneName


def validate_extraction_inputs(
    dataset_value: str, backbone_value: str, shard_count_value: str
) -> ExtractionOutputs:
    """Validate externally supplied identifiers and the shard-count range.

    Args:
        dataset_value: User-provided dataset identifier.
        backbone_value: User-provided feature encoder identifier.
        shard_count_value: Decimal shard count from the manual dispatch form.

    Returns:
        Validated GitHub output values with a zero-based shard-index array.

    Raises:
        ValueError: If an identifier is unknown or the shard count is not 1–64.

    Notes:
        Validation precedes JSON serialization so untrusted dispatch text
        cannot become a matrix expression or shell fragment.
    """
    if dataset_value not in DATASETS:
        raise ValueError(f"unsupported dataset: {dataset_value!r}")
    if backbone_value not in BACKBONES:
        raise ValueError(f"unsupported backbone: {backbone_value!r}")
    if not re.fullmatch(r"[0-9]+", shard_count_value):
        raise ValueError("shards must be an integer between 1 and 64")
    shard_count = int(shard_count_value)
    if not 1 <= shard_count <= 64:
        raise ValueError("shards must be an integer between 1 and 64")

    # Set membership above narrows each external string to its registered
    # literal type before it is returned as a typed workflow value.
    dataset: DatasetName = dataset_value
    backbone: BackboneName = backbone_value
    return {
        "shards": json.dumps(list(range(shard_count)), separators=(",", ":")),
        "shard_count": str(shard_count),
        "dataset": dataset,
        "backbone": backbone,
    }


def write_github_outputs(outputs: ExtractionOutputs, output_path: Path) -> None:
    """Append validated extraction metadata to the runner output file.

    Args:
        outputs: Validated output record returned by the input validator.
        output_path: Existing file named by the GitHub ``GITHUB_OUTPUT`` var.

    Returns:
        ``None`` after each key-value pair has been appended.

    Raises:
        OSError: If the workflow output file cannot be opened or written.

    Notes:
        Values are constrained to JSON indices and registered identifier
        tokens, so each record fits GitHub's one-line key-value format.
    """
    with output_path.open("a", encoding="utf-8") as output_file:
        for key, value in outputs.items():
            output_file.write(f"{key}={value}\n")


def main(argv: list[str] | None = None) -> int:
    """Validate command-line dispatch inputs and write workflow outputs.

    Args:
        argv: Optional command-line arguments for automated tests.

    Returns:
        Zero after all validated values have been written.

    Raises:
        SystemExit: Through argparse for invalid identifiers, ranges, or paths.

    Notes:
        The CLI is read-only except for the explicitly supplied GitHub output
        file; it does not access datasets, weights, or feature caches.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--shards", required=True)
    parser.add_argument("--github-output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        outputs = validate_extraction_inputs(args.dataset, args.backbone, args.shards)
        write_github_outputs(outputs, args.github_output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
