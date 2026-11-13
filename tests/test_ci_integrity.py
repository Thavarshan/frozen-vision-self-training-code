"""Test CI matrix parsing, result collection, and seed-extension safety.

All tests use temporary directories and synthetic JSON records. They verify
workflow helpers without dispatching workflows, training models, or modifying
committed result artifacts.
"""

import json
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest

CODE: Path = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
from ci_collect import merge_artifacts  # noqa: E402
from ci_matrix import parse_cells, write_github_outputs  # noqa: E402
from ci_stage_results import stage_results, stage_tagged_results, suffixed_tag  # noqa: E402
from ssl_lib.provenance import canonical_hash, workflow_context_identity  # noqa: E402
from ssl_lib.types import (  # noqa: E402
    BackboneName,
    ConfigName,
    DatasetBundle,
    DatasetName,
    ModelProvenance,
)


class SyntheticManifest(TypedDict, total=False):
    """Hold only the explicit identity fields used by workflow tests.

    Notes:
        ``base_config`` is present for suffixed extension runs and absent from
        the simple canonical artifact used by collector tests.
    """

    dataset: str
    backbone: str
    labels_per_class: int
    base_config: str
    tag: str
    seed: int
    source: dict[str, object]
    workflow_context: dict[str, str]


class SyntheticProvenance(TypedDict):
    """Pair a synthetic manifest with its deterministic content hash.

    Notes:
        This mirrors the JSON provenance envelope consumed by the workflow
        helpers without weakening test fixture types to ``Any``.
    """

    manifest: SyntheticManifest
    sha256: str


class SyntheticRecord(TypedDict):
    """Represent a collector fixture with validated result identity fields.

    Notes:
        Additional run details are intentionally omitted because the tests
        exercise artifact trust boundaries, not full training output schemas.
    """

    tag: str
    dataset: str
    backbone: str
    labels_per_class: int
    seed: int
    test_acc: float
    provenance: SyntheticProvenance


class SeedExtensionRecord(SyntheticRecord):
    """Represent a suffixed synthetic record with its validated base config.

    Notes:
        The helper verifies both the output tag and the manifest's base recipe.
    """

    base_config: str


def _synthetic_dataset(_name: DatasetName) -> DatasetBundle:
    """Build tiny deterministic image-label pairs for shard-combine tests.

    Args:
        _name: Dataset identifier accepted by the mocked production loader.

    Returns:
        Four-sample train and test splits with two integer classes.

    Notes:
        Placeholder strings are sufficient because combination reads the
        source label order and does not open image items.
    """
    return {
        "train_items": ["a", "b", "c", "d"],
        "test_items": ["e", "f", "g", "h"],
        "train_labels": np.array([0, 0, 1, 1], dtype=np.int64),
        "test_labels": np.array([0, 0, 1, 1], dtype=np.int64),
        "class_names": ["class0", "class1"],
    }


def test_matrix_parser_rejects_injection_and_duplicate_seeds() -> None:
    """Reject untrusted cell syntax before it becomes workflow input.

    Returns:
        ``None`` when injection-like configs, duplicate seeds, and unknown
        budgets all raise the expected validation errors.

    Notes:
        These inputs exercise the matrix parser's trust boundary without
        launching a workflow or executing the embedded shell-looking string.
    """
    with pytest.raises(ValueError, match="unknown configuration"):
        parse_cells("cifar10:dinov2_vitb14:4:$(touch /tmp/pwned):42")
    with pytest.raises(ValueError, match="unique integers"):
        parse_cells("cifar10:dinov2_vitb14:4:full:42,42")
    with pytest.raises(ValueError, match="configured"):
        parse_cells("cifar10:dinov2_vitb14:3:full:42")


def test_matrix_helper_writes_github_outputs_without_shell_parsing(tmp_path: Path) -> None:
    """Serialize the workflow matrix and explicit empty state as file outputs.

    Args:
        tmp_path: Pytest-owned temporary directory for the output protocol file.

    Returns:
        ``None`` after checking the exact machine-readable values written.

    Notes:
        This exercises the workflow-facing adapter with an empty matrix; no
        shell, GitHub runner, model, or experiment dataset is required.
    """
    output_file = tmp_path / "github-output"
    output_file.write_text("", encoding="utf-8")

    write_github_outputs({"include": []}, output_file)

    assert output_file.read_text(encoding="utf-8").splitlines() == [
        'matrix={"include":[]}',
        "empty=true",
    ]


def test_shard_bounds_cover_inputs_and_reject_invalid_indices() -> None:
    """Check shard ranges partition an input and reject invalid requests.

    Returns:
        ``None`` after asserting exact coverage and boundary failures.

    Notes:
        The fixture uses ten synthetic indices so the final shard is shorter,
        matching real uneven extraction batches.
    """
    from extract_shard import shard_bounds

    bounds = [shard_bounds(10, shard, 3) for shard in range(3)]
    assert bounds == [(0, 4), (4, 8), (8, 10)]
    assert bounds[0][0] == 0 and bounds[-1][1] == 10
    with pytest.raises(ValueError):
        shard_bounds(10, 3, 3)
    with pytest.raises(ValueError):
        shard_bounds(10, 0, 0)


def _result_record() -> SyntheticRecord:
    """Create an in-memory result with a valid content-addressed manifest.

    Returns:
        JSON-compatible synthetic result metadata and provenance wrapper.

    Notes:
        No research output is used; this record exists only in a temporary test
        directory and has a hash computed from its exact manifest mapping.
    """
    manifest: SyntheticManifest = {
        "dataset": "cifar10",
        "backbone": "dinov2_vitb14",
        "labels_per_class": 4,
        "tag": "smoke",
        "seed": 42,
        "source": {"git_revision": "b" * 40},
        "workflow_context": {
            "parent_repository_revision": "a" * 40,
            "implementation_repository_revision": "b" * 40,
        },
    }
    return {
        "tag": manifest["tag"],
        "dataset": manifest["dataset"],
        "backbone": manifest["backbone"],
        "labels_per_class": manifest["labels_per_class"],
        "seed": manifest["seed"],
        "test_acc": 50.0,
        "provenance": {"manifest": manifest, "sha256": canonical_hash(manifest)},
    }


def test_collector_validates_and_does_not_overwrite_results(tmp_path: Path) -> None:
    """Stage one valid result, skip byte-identical data, and reject conflicts.

    Args:
        tmp_path: Pytest-owned temporary root for source and destination trees.

    Returns:
        ``None`` after validating both idempotent staging and overwrite safety.

    Notes:
        All files live under the isolated temporary root; no repository result
        or artifact directory is touched.
    """
    source = tmp_path / "artifact"
    source.mkdir()
    artifact = source / "smoke_s42.json"
    artifact.write_text(json.dumps(_result_record()))
    project = tmp_path / "repo"

    assert merge_artifacts(source, project) == 1
    destination = project / "results/cifar10/dinov2_vitb14/n4/smoke_s42.json"
    assert destination.read_text() == artifact.read_text()
    assert merge_artifacts(source, project) == 0

    assert (
        merge_artifacts(
            source,
            project,
            expected_implementation_revision="b" * 40,
            expected_parent_revision="a" * 40,
        )
        == 0
    )
    with pytest.raises(ValueError, match="implementation revision"):
        merge_artifacts(
            source,
            tmp_path / "other-repo",
            expected_implementation_revision="c" * 40,
        )
    with pytest.raises(ValueError, match="research repository revision"):
        merge_artifacts(
            source,
            tmp_path / "other-repo",
            expected_parent_revision="d" * 40,
        )

    destination.write_text("different content")
    with pytest.raises(FileExistsError, match="review and choose a new tag"):
        merge_artifacts(source, project)


def test_collector_rejects_tampered_provenance(tmp_path: Path) -> None:
    """Reject a record whose embedded manifest no longer matches its hash.

    Args:
        tmp_path: Pytest-owned temporary root for the synthetic artifact.

    Returns:
        ``None`` after the collector raises the expected provenance error.

    Notes:
        Only the manifest is changed; its original SHA-256 wrapper remains,
        isolating integrity validation from all other artifact checks.
    """
    source = tmp_path / "artifact"
    source.mkdir()
    record = _result_record()
    record["provenance"]["manifest"]["seed"] = 99
    (source / "smoke_s42.json").write_text(json.dumps(record))

    with pytest.raises(ValueError, match="provenance hash"):
        merge_artifacts(source, tmp_path / "repo")


def _seed_extension_record(
    config: ConfigName = "full", suffix: str = "rerun-a", seed: int = 42
) -> SeedExtensionRecord:
    """Build synthetic provenance for one newly executed seed extension.

    Args:
        config: Registered base recipe included in the run identity.
        suffix: Unique lowercase variant for the new execution.
        seed: Synthetic non-negative run seed.

    Returns:
        Result JSON mapping with a matching manifest fingerprint.

    Notes:
        The fixture intentionally makes the tag differ from canonical history;
        the helper must never stage a result based only on a base config name.
    """
    tag = suffixed_tag(config, suffix)
    manifest: SyntheticManifest = {
        "dataset": "cifar10",
        "backbone": "dinov2_vitb14",
        "labels_per_class": 4,
        "base_config": config,
        "tag": tag,
        "seed": seed,
    }
    return {
        "tag": tag,
        "dataset": manifest["dataset"],
        "backbone": manifest["backbone"],
        "labels_per_class": manifest["labels_per_class"],
        "seed": manifest["seed"],
        "base_config": config,
        "test_acc": 50.0,
        "provenance": {"manifest": manifest, "sha256": canonical_hash(manifest)},
    }


def test_seed_extension_stages_only_suffixed_provenance_verified_records(
    tmp_path: Path,
) -> None:
    """Stage only the requested new tag and never reuse canonical history.

    Args:
        tmp_path: Pytest-owned temporary source and upload directories.

    Returns:
        ``None`` after confirming the matching tagged artifact is copied once.

    Notes:
        A canonical ``full`` file is deliberately present beside the tagged
        file. The upload helper must read only the requested suffixed identity.
    """
    results = tmp_path / "results"
    output = tmp_path / "upload"
    results.mkdir()
    (results / "full_s42.json").write_text(json.dumps({"test_acc": 49.0}))
    record = _seed_extension_record()
    source = results / "full_rerun-a_s42.json"
    source.write_text(json.dumps(record))

    assert (
        stage_results(
            results,
            output,
            dataset="cifar10",
            backbone="dinov2_vitb14",
            budget=4,
            config="full",
            suffix="rerun-a",
            seeds=[42],
        )
        == 1
    )
    assert json.loads((output / source.name).read_text()) == record
    with pytest.raises(FileExistsError, match="overwrite"):
        stage_results(
            results,
            output,
            dataset="cifar10",
            backbone="dinov2_vitb14",
            budget=4,
            config="full",
            suffix="rerun-a",
            seeds=[42],
        )


def test_seed_extension_rejects_invalid_suffix_missing_and_tampered_provenance(
    tmp_path: Path,
) -> None:
    """Reject unsafe suffixes, absent files, and altered manifests.

    Args:
        tmp_path: Pytest-owned temporary directory for synthetic result files.

    Returns:
        ``None`` after asserting each invalid input fails before upload.

    Notes:
        Each rejection case exercises a separate validation boundary: workflow
        input grammar, required artifact existence, and provenance integrity.
    """
    with pytest.raises(ValueError, match="run suffix"):
        suffixed_tag("full", "../escape")
    results = tmp_path / "results"
    results.mkdir()
    output = tmp_path / "upload"
    with pytest.raises(ValueError, match="missing or non-regular"):
        stage_results(
            results,
            output,
            dataset="cifar10",
            backbone="dinov2_vitb14",
            budget=4,
            config="full",
            suffix="fresh",
            seeds=[42],
        )
    tampered = _seed_extension_record(suffix="fresh")
    tampered["provenance"]["manifest"]["seed"] = 7
    (results / "full_fresh_s42.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="fingerprint is invalid"):
        stage_results(
            results,
            output,
            dataset="cifar10",
            backbone="dinov2_vitb14",
            budget=4,
            config="full",
            suffix="fresh",
            seeds=[42],
        )


def test_train_grid_stages_only_a_canonical_tag_with_matching_provenance(
    tmp_path: Path,
) -> None:
    """Stage one train-grid result after exact canonical identity validation.

    Args:
        tmp_path: Pytest-owned result and upload directories.

    Returns:
        ``None`` after confirming the generic tag adapter accepts a matching
        canonical record and does not need seed-extension suffix semantics.

    Notes:
        The file contains synthetic metrics and provenance. This tests the
        train-grid helper interface without touching historical result files.
    """
    manifest: dict[str, object] = {
        "dataset": "cifar10",
        "backbone": "dinov2_vitb14",
        "labels_per_class": 4,
        "base_config": "full",
        "tag": "full",
        "seed": 42,
    }
    record = {
        **manifest,
        "test_acc": 50.0,
        "provenance": {"manifest": manifest, "sha256": canonical_hash(manifest)},
    }
    results = tmp_path / "results"
    results.mkdir()
    source = results / "full_s42.json"
    source.write_text(json.dumps(record), encoding="utf-8")
    output = tmp_path / "upload"

    assert (
        stage_tagged_results(
            results,
            output,
            dataset="cifar10",
            backbone="dinov2_vitb14",
            budget=4,
            config="full",
            tag="full",
            seeds=[42],
        )
        == 1
    )
    assert json.loads((output / source.name).read_text(encoding="utf-8")) == record
    with pytest.raises(ValueError, match="start with"):
        stage_tagged_results(
            results,
            tmp_path / "invalid-upload",
            dataset="cifar10",
            backbone="dinov2_vitb14",
            budget=4,
            config="full",
            tag="supervised_only",
            seeds=[42],
        )


def _create_shards(
    directory: Path,
    starts: list[int],
    ends: list[int],
    parent_revision: str | None = None,
) -> None:
    """Write small synthetic, checksummed feature shards for each split.

    Args:
        directory: Temporary folder receiving shard NPZ and metadata files.
        starts: Inclusive first sample index of each contiguous shard.
        ends: Exclusive final sample index of each contiguous shard.
        parent_revision: Optional synthetic research-workflow commit to record.

    Returns:
        ``None`` after all requested train and test shard pairs are written.

    Notes:
        The feature width matches the DINOv2 descriptor, while all feature and
        label values are synthetic and never loaded from a dataset or model.
    """
    import extract_shard
    from ssl_lib import extract

    directory.mkdir(parents=True, exist_ok=True)
    backbone: BackboneName = "dinov2_vitb14"
    model: ModelProvenance = {
        "manifest": extract._model_manifest(backbone),
        "model_state_sha256": "a" * 64,
        "state_hash_scope": "synthetic test state",
        "libraries": {"torch": "test", "torchvision": None},
    }
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    for split in ("train", "test"):
        for shard, (lo, hi) in enumerate(zip(starts, ends)):
            features = np.full((hi - lo, 768), shard, dtype=np.float32)
            source: dict[str, object] = {"revision": "synthetic", "git_revision": "b" * 40}
            if parent_revision is not None:
                source["workflow_context"] = workflow_context_identity(parent_revision, "b" * 40)
            extract_shard._atomic_shard(
                directory / f"{split}_shard{shard:03d}.npz",
                features=features,
                labels=labels[lo:hi],
                lo=lo,
                hi=hi,
                model_provenance=model,
                source=source,
            )


def test_combine_shards_requires_exact_coverage_and_writes_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combine contiguous synthetic shards into a validated local cache.

    Args:
        tmp_path: Isolated temporary directory for shards and cache output.
        monkeypatch: Pytest fixture replacing the dataset loader and cache root.

    Returns:
        ``None`` after asserting exact cache size, provenance, and array shape.

    Notes:
        The loader is replaced with four synthetic samples, so this test makes
        no network requests and cannot download images or pretrained weights.
    """
    import extract_shard
    from ssl_lib import extract

    shards = tmp_path / "shards"
    parent_revision = "a" * 40
    _create_shards(shards, [0, 2], [2, 4], parent_revision)
    monkeypatch.setattr(extract_shard, "get_dataset", _synthetic_dataset)
    monkeypatch.setattr(extract, "FEATURES_ROOT", tmp_path / "features")
    monkeypatch.setattr(
        extract,
        "source_identity",
        lambda: {"git_revision": "b" * 40, "working_tree_dirty": False},
    )
    from extract_shard import CombineOptions

    extract_shard.combine(CombineOptions("cifar10", "dinov2_vitb14", shards, parent_revision))

    cache = extract.validate_cache("cifar10", "dinov2_vitb14")
    assert cache["legacy"] is False
    assert cache["meta"]["workflow_context"] == {
        "parent_repository_revision": parent_revision,
        "implementation_repository_revision": "b" * 40,
    }
    loaded = extract.load_features("cifar10", "dinov2_vitb14")
    assert loaded["X_train"].shape == (4, 768)


def test_combine_shards_rejects_a_different_workflow_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject shards created for a different parent workflow commit.

    Args:
        tmp_path: Isolated temporary directory for synthetic shard files.
        monkeypatch: Pytest fixture replacing dataset loading with local labels.

    Returns:
        ``None`` after the mismatched workflow context raises before cache write.

    Notes:
        The expected parent revision models the caller's checked-out workflow;
        each shard records a different synthetic parent revision.
    """
    import extract_shard

    shards = tmp_path / "shards"
    _create_shards(shards, [0, 2], [2, 4], "c" * 40)
    monkeypatch.setattr(extract_shard, "get_dataset", _synthetic_dataset)
    from extract_shard import CombineOptions

    with pytest.raises(ValueError, match="workflow context"):
        extract_shard.combine(CombineOptions("cifar10", "dinov2_vitb14", shards, "a" * 40))


def test_combine_shards_rejects_coverage_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject shard sets with a missing interval before cache creation.

    Args:
        tmp_path: Isolated temporary directory for synthetic shard files.
        monkeypatch: Pytest fixture replacing the dataset loader.

    Returns:
        ``None`` after asserting the interval gap raises a validation error.

    Notes:
        Shard sample ranges are deliberately discontinuous, and the mocked
        loader supplies only synthetic labels so no external assets are needed.
    """
    import extract_shard

    shards = tmp_path / "shards"
    _create_shards(shards, [0, 2], [1, 4])
    monkeypatch.setattr(extract_shard, "get_dataset", _synthetic_dataset)
    with pytest.raises(ValueError, match="contiguous shard"):
        from extract_shard import CombineOptions

        extract_shard.combine(CombineOptions("cifar10", "dinov2_vitb14", shards))
