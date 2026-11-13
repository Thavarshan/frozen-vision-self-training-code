"""Test typed workflow adapters without starting compute jobs.

The helpers validate dispatch values and file inventories using temporary
directories; tests never download data, load pretrained weights, or write
committed outputs.
"""

import sys
from pathlib import Path

import pytest

CODE: Path = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
from audit_result_records import audit_result_tree  # noqa: E402
from ci_matrix import missing  # noqa: E402
from ci_prepare_extract import validate_extraction_inputs, write_github_outputs  # noqa: E402
from ci_validate_shards import validate_shard_files  # noqa: E402


def test_extract_dispatch_inputs_are_narrowed_before_output(tmp_path: Path) -> None:
    """Emit only validated dataset, backbone, and zero-based shard values.

    Args:
        tmp_path: Pytest-owned directory for the GitHub output protocol file.

    Returns:
        ``None`` after validating one successful and one rejected dispatch.

    Notes:
        The test covers a two-shard matrix and malformed external text without
        invoking the extraction workflow or reading any image dataset.
    """
    outputs = validate_extraction_inputs("cifar10", "dinov2_vitb14", "2")
    output_path = tmp_path / "github-output"
    output_path.write_text("", encoding="utf-8")

    write_github_outputs(outputs, output_path)

    assert output_path.read_text(encoding="utf-8").splitlines() == [
        "shards=[0,1]",
        "shard_count=2",
        "dataset=cifar10",
        "backbone=dinov2_vitb14",
    ]
    with pytest.raises(ValueError, match="unsupported dataset"):
        validate_extraction_inputs("$(touch /tmp/pwned)", "dinov2_vitb14", "2")
    with pytest.raises(ValueError, match="between 1 and 64"):
        validate_extraction_inputs("cifar10", "dinov2_vitb14", "65")


def test_shard_inventory_requires_exact_train_and_test_files(tmp_path: Path) -> None:
    """Accept a complete shard set and reject a missing or unexpected file.

    Args:
        tmp_path: Pytest-owned directory that receives synthetic empty shard names.

    Returns:
        ``None`` after checking exact-set validation for two partitions.

    Notes:
        The helper checks filenames before combine; empty files keep this test
        independent of NumPy serialization and feature extraction.
    """
    expected = {
        f"{split}_shard{index:03d}.npz" for split in ("train", "test") for index in range(2)
    }
    for name in expected:
        (tmp_path / name).touch()

    assert validate_shard_files(tmp_path, 2) == expected
    (tmp_path / "train_shard001.npz").unlink()
    with pytest.raises(ValueError, match="missing="):
        validate_shard_files(tmp_path, 2)
    (tmp_path / "unexpected.npz").touch()
    with pytest.raises(ValueError, match="unexpected="):
        validate_shard_files(tmp_path, 2)


def test_matrix_reads_completed_runs_from_an_explicit_results_root(tmp_path: Path) -> None:
    """Exclude completed seeds from a caller-selected result tree.

    Args:
        tmp_path: Isolated root receiving one synthetic completed result path.

    Returns:
        ``None`` after checking the explicit root controls matrix omissions.

    Notes:
        This helper only inspects paths. The training runner validates run
        provenance before it resumes or stages any result.
    """
    cell = tmp_path / "cifar10" / "dinov2_vitb14" / "n4"
    cell.mkdir(parents=True)
    (cell / "full_s42.json").write_text("{}", encoding="utf-8")

    assert missing("cifar10", "dinov2_vitb14", 4, "full", [42, 123], tmp_path) == [123]


def test_empty_result_audit_is_exploratory_only_when_opted_in(tmp_path: Path) -> None:
    """Keep an empty partial matrix from appearing to be a complete audit.

    Args:
        tmp_path: Pytest-owned empty result directory.

    Returns:
        ``None`` after verifying strict rejection and explicit exploratory status.

    Notes:
        The audit reads no manuscript or saved results. Zero artifacts and
        zero paired cells are retained as an explicit incomplete outcome.
    """
    with pytest.raises(ValueError, match="missing primary cells"):
        audit_result_tree(tmp_path)

    summary = audit_result_tree(tmp_path, allow_incomplete=True)
    assert summary["artifact_count"] == 0
    assert summary["paired_cell_count"] == 0
    assert summary["exploratory"] is True
    assert summary["problems"]
