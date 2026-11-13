#!/usr/bin/env python3
"""Validate that a downloaded feature-extraction shard set is complete.

The combine workflow calls this helper before loading any shard arrays. It
compares the exact expected train/test filename set with the downloaded files.

Notes:
    Validation is read-only and does not open, rewrite, or merge any shard.
    The next combine command remains responsible for checksum, coverage, and
    feature-shape validation before writing a feature cache.
"""

import argparse
from pathlib import Path


def validate_shard_files(directory: Path, shard_count: int) -> set[str]:
    """Check that every train/test shard exists and no extra shard is present.

    Args:
        directory: Folder containing the downloaded ``*.npz`` shard files.
        shard_count: Expected number of shards in each data split.

    Returns:
        Exact set of filenames validated for both splits.

    Raises:
        ValueError: If the count is outside 1–64 or filenames are missing or
            unexpected.
        OSError: If the shard directory cannot be listed.

    Notes:
        Filenames use zero-padded shard indices; matching only the expected
        count would miss duplicate indices and orphaned arrays.
    """
    if isinstance(shard_count, bool) or not isinstance(shard_count, int):
        raise ValueError("shard count must be an integer between 1 and 64")
    if not 1 <= shard_count <= 64:
        raise ValueError("shard count must be an integer between 1 and 64")
    if not directory.is_dir():
        raise ValueError(f"shard directory does not exist: {directory}")
    expected = {
        f"{split}_shard{index:03d}.npz"
        for split in ("train", "test")
        for index in range(shard_count)
    }
    actual = {path.name for path in directory.glob("*.npz")}
    if actual != expected:
        raise ValueError(
            "shard files differ: "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )
    return expected


def main(argv: list[str] | None = None) -> int:
    """Parse the expected shard count and validate its local directory.

    Args:
        argv: Optional CLI arguments used by automated tests.

    Returns:
        Zero after the expected files pass exact-set validation.

    Raises:
        SystemExit: Through argparse for invalid counts or shard inventories.

    Notes:
        This helper is read-only; combining and cache creation happen in the
        following workflow step after every shard name is accounted for.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        validate_shard_files(args.directory, args.shard_count)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
