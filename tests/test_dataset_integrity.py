"""Test exact dataset partitions and deterministic class-wise sampling.

All labels and indices are synthetic arrays. Temporary split files replace the
committed split directory during integrity checks, so these tests do not need
source datasets or pretrained encoders.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from ssl_lib import datasets


def test_partition_requires_disjoint_exhaustive_indices() -> None:
    """Require partitions to be disjoint and cover every source row once.

    Returns:
        ``None`` after checking valid, duplicate, overlapping, and missing cases.

    Notes:
        Index vectors use int64 and are sorted only for the coverage assertion;
        the production function preserves its input ordering.
    """
    first, second = datasets.validate_partition(
        np.array([2, 0], dtype=np.int64), np.array([1, 3], dtype=np.int64), 4, "sample"
    )
    np.testing.assert_array_equal(np.sort(np.concatenate((first, second))), np.arange(4))

    with pytest.raises(ValueError, match="duplicates"):
        datasets.validate_partition(
            np.array([0, 0], dtype=np.int64), np.array([1, 2], dtype=np.int64), 3, "sample"
        )
    with pytest.raises(ValueError, match="overlap"):
        datasets.validate_partition(
            np.array([0, 1], dtype=np.int64), np.array([1, 2], dtype=np.int64), 3, "sample"
        )
    with pytest.raises(ValueError, match="cover"):
        datasets.validate_partition(
            np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), 3, "sample"
        )


def test_budget_split_is_seeded_and_exact() -> None:
    """Select the exact per-class label budget reproducibly for one seed.

    Returns:
        ``None`` after checking deterministic indices, quotas, and invalid budgets.

    Notes:
        The input contains five synthetic examples per class, allowing both the
        exact two-label quota and an impossible over-budget request to be tested.
    """
    labels = np.repeat(np.arange(3), 5)
    a = datasets.budget_split(labels, 2, 42)
    b = datasets.budget_split(labels, 2, 42)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert len(a[0]) == 6
    assert len(a[1]) == 9
    assert [int(np.sum(labels[a[0]] == c)) for c in range(3)] == [2, 2, 2]

    with pytest.raises(ValueError, match="positive integer"):
        datasets.budget_split(labels, 0, 42)
    with pytest.raises(ValueError, match="needs 6"):
        datasets.budget_split(labels, 6, 42)


def test_val_test_split_validates_existing_file_and_stratification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate a saved validation/test partition and its class stratification.

    Args:
        tmp_path: Pytest-owned location for a synthetic split JSON file.
        monkeypatch: Fixture redirecting split storage and per-class quota.

    Returns:
        ``None`` after checking generated indices and rejecting overlap.

    Notes:
        Two classes with four labels each provide enough samples for one
        validation item per class and a disjoint six-item test partition.
    """
    labels = np.repeat(np.arange(2), 4)
    monkeypatch.setattr(datasets, "SPLITS_DIR", tmp_path)
    monkeypatch.setitem(datasets.VAL_PER_CLASS, "cifar10", 1)

    val_idx, test_idx = datasets.val_test_split("cifar10", labels)
    assert len(val_idx) == 2
    assert len(test_idx) == 6
    assert set(labels[val_idx]) == {0, 1}

    split_path = tmp_path / "cifar10.json"
    split_path.write_text(json.dumps({"val_idx": [0, 1], "test_idx": [1, 2, 3, 4, 5, 6]}))
    with pytest.raises(ValueError, match="overlap"):
        datasets.val_test_split("cifar10", labels)


def test_eurosat_split_roundtrip_checks_total_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persist and reload a deterministic EuroSAT labelled/pool partition.

    Args:
        tmp_path: Temporary root receiving the generated EuroSAT split file.
        monkeypatch: Fixture replacing the split directory with the temp root.

    Returns:
        ``None`` after verifying exact sizes and identical repeated indices.

    Notes:
        Synthetic labels provide ten samples in each of two classes. The saved
        split should allocate eight per class to training and two to the pool.
    """
    labels = np.repeat(np.arange(2), 10)
    monkeypatch.setattr(datasets, "SPLITS_DIR", tmp_path)

    train_idx, pool_idx = datasets._eurosat_pool_split(labels)
    assert len(train_idx) == 16
    assert len(pool_idx) == 4
    again = datasets._eurosat_pool_split(labels)
    np.testing.assert_array_equal(train_idx, again[0])
    np.testing.assert_array_equal(pool_idx, again[1])
