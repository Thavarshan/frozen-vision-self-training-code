#!/usr/bin/env python3
"""Validate and stage experiment artifacts without replacing saved results.

The collector is the workflow trust boundary for uploaded run JSON. It checks
file containment, size, required metadata, value ranges, and provenance before
copying any result into the canonical repository tree.

Notes:
    Artifact content remains untrusted after JSON parsing. The collector first
    narrows each dynamic object by validating its shape and identity, then uses
    it only to choose a destination path and preserve the original file bytes.
"""

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TypedDict, cast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssl_lib.provenance import canonical_hash  # noqa: E402
from ssl_lib.types import BackboneName, DatasetName  # noqa: E402

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASETS: set[DatasetName] = {"cifar10", "cifar100", "eurosat", "cub200"}
BACKBONES: set[BackboneName] = {"dinov2_vitb14", "dino_vitb16", "clip_vitb16"}
TAG_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ArtifactRecord(TypedDict, total=False):
    """Expose the result fields consumed after artifact validation.

    Notes:
        Other result keys remain preserved in the same dictionary and are
        copied as original JSON bytes; this partial record narrows only fields
        that determine the destination path.
    """

    dataset: DatasetName
    backbone: BackboneName
    labels_per_class: int
    provenance: dict[str, object]


def _load_artifact(path: Path, source_root: Path) -> ArtifactRecord:
    """Read one artifact and verify file containment and record integrity.

    Args:
        path: Candidate JSON file found under the uploaded artifact folder.
        source_root: Resolved root directory that must contain the file.

    Returns:
        Validated string-keyed result object.

    Raises:
        ValueError: If the path, JSON, run identity, accuracy, or provenance is
            malformed or inconsistent.
        OSError: If metadata or file contents cannot be read.

    Notes:
        Symlinks and oversized files are rejected before parsing. The manifest
        hash protects its identity fields against accidental or partial edits.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"refusing non-regular result artifact: {path}")
    resolved = path.resolve()
    if source_root not in resolved.parents:
        raise ValueError(f"artifact path resolves outside source directory: {path}")
    if path.stat().st_size > 10 * 1024 * 1024:
        raise ValueError(f"result artifact is unexpectedly large: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid result artifact {path}: {exc}") from exc
    if not isinstance(record, dict) or not all(isinstance(key, str) for key in record):
        raise ValueError(f"result artifact must contain a JSON object: {path}")
    record = cast(dict[str, object], record)
    required = {"tag", "seed", "dataset", "backbone", "labels_per_class", "test_acc", "provenance"}
    if not required.issubset(record):
        raise ValueError(f"result artifact is missing required metadata: {path}")
    dataset, backbone, tag = record["dataset"], record["backbone"], record["tag"]
    if not isinstance(dataset, str) or not isinstance(backbone, str):
        raise ValueError(f"unknown dataset/backbone in result artifact: {path}")
    if dataset not in DATASETS or backbone not in BACKBONES:
        raise ValueError(f"unknown dataset/backbone in result artifact: {path}")
    if not isinstance(tag, str) or not TAG_PATTERN.fullmatch(tag):
        raise ValueError(f"invalid result tag in artifact: {path}")
    raw_seed = record["seed"]
    raw_budget = record["labels_per_class"]
    raw_accuracy = record["test_acc"]
    if (
        isinstance(raw_seed, bool)
        or not isinstance(raw_seed, int)
        or isinstance(raw_budget, bool)
        or not isinstance(raw_budget, int)
        or isinstance(raw_accuracy, bool)
        or not isinstance(raw_accuracy, (int, float))
    ):
        raise ValueError(f"invalid numeric metadata in result artifact: {path}")
    seed, budget, accuracy = raw_seed, raw_budget, float(raw_accuracy)
    if seed < 0 or budget < 1 or not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
        raise ValueError(f"invalid seed, budget or test accuracy in artifact: {path}")
    if path.name != f"{tag}_s{seed}.json":
        raise ValueError(f"filename and embedded tag/seed disagree: {path.name}")
    provenance = record["provenance"]
    if not isinstance(provenance, dict) or not isinstance(provenance.get("manifest"), dict):
        raise ValueError(f"result artifact lacks a provenance manifest: {path}")
    provenance = cast(dict[str, object], provenance)
    manifest = provenance.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError(f"result artifact lacks a provenance manifest: {path}")
    manifest = cast(dict[str, object], manifest)
    if provenance.get("sha256") != canonical_hash(manifest):
        raise ValueError(f"result artifact provenance hash is invalid: {path}")
    expected = {
        "dataset": dataset,
        "backbone": backbone,
        "labels_per_class": budget,
        "tag": tag,
        "seed": seed,
    }
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"result metadata differs from provenance manifest: {path}")
    # Required metadata and value types were checked above; this cast narrows
    # only the fields merge_artifacts uses to construct the destination path.
    return cast(ArtifactRecord, record)


def _validate_workflow_context(
    record: ArtifactRecord,
    expected_implementation_revision: str | None,
    expected_parent_revision: str | None,
) -> None:
    """Require result provenance to match an explicitly pinned workflow run.

    Args:
        record: Artifact already checked for valid run identity and manifest hash.
        expected_implementation_revision: Checked-out code commit, when supplied.
        expected_parent_revision: Research workflow commit, when supplied.

    Returns:
        ``None`` when every requested revision is recorded consistently.

    Raises:
        ValueError: If a requested revision is malformed, missing, or mismatched.

    Notes:
        Local collector use stays backwards compatible when neither expected
        revision is supplied. GitHub collection supplies both so a valid hash
        alone cannot make an artifact from another checkout look current.
    """
    for label, revision in (
        ("implementation", expected_implementation_revision),
        ("research repository", expected_parent_revision),
    ):
        if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"expected {label} revision must be a lowercase 40-character SHA")
    if expected_implementation_revision is None and expected_parent_revision is None:
        return

    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("result artifact has no provenance envelope")
    manifest = provenance.get("manifest")
    if not isinstance(manifest, dict):
        raise ValueError("result artifact has no provenance manifest")
    source = manifest.get("source")
    source_revision = source.get("git_revision") if isinstance(source, dict) else None
    if (
        expected_implementation_revision is not None
        and source_revision != expected_implementation_revision
    ):
        raise ValueError("result implementation revision differs from the pinned checkout")
    if expected_parent_revision is not None:
        workflow_context = manifest.get("workflow_context")
        if not isinstance(workflow_context, dict):
            raise ValueError("result lacks workflow revision context")
        if workflow_context.get("parent_repository_revision") != expected_parent_revision:
            raise ValueError("result research repository revision differs from this workflow")
        if workflow_context.get("implementation_repository_revision") != source_revision:
            raise ValueError("result workflow context differs from its implementation provenance")


def merge_artifacts(
    source: Path,
    project_root: Path = PROJECT_ROOT,
    *,
    expected_implementation_revision: str | None = None,
    expected_parent_revision: str | None = None,
) -> int:
    """Validate an artifact tree and atomically add its new result files.

    Args:
        source: Directory containing uploaded result JSON files.
        project_root: Repository root receiving validated ``results/`` files.
        expected_implementation_revision: Optional exact implementation commit
            required by the active parent workflow.
        expected_parent_revision: Optional exact research workflow commit
            required by the active run.

    Returns:
        Count of newly copied files; exact-byte duplicates are skipped.

    Raises:
        ValueError: If the source is missing, empty, or any artifact is invalid.
        FileExistsError: If a result path exists with different content.
        OSError: If a result cannot be staged atomically.

    Notes:
        Every artifact is validated and destinations are checked before writes
        begin. Each file is copied through a same-directory temporary and
        replaced atomically, preserving exact uploaded bytes.
    """
    source = Path(source).resolve()
    project_root = Path(project_root).resolve()
    if not source.is_dir():
        raise ValueError(f"artifact directory does not exist: {source}")
    artifacts = sorted(source.rglob("*_s*.json"))
    if not artifacts:
        raise ValueError(f"no result JSON artifacts found under {source}")

    pending: list[tuple[Path, Path]] = []
    destinations: set[Path] = set()
    for path in artifacts:
        record = _load_artifact(path, source)
        _validate_workflow_context(
            record, expected_implementation_revision, expected_parent_revision
        )
        dataset = record.get("dataset")
        backbone = record.get("backbone")
        budget_value = record.get("labels_per_class")
        if (
            not isinstance(dataset, str)
            or not isinstance(backbone, str)
            or isinstance(budget_value, bool)
            or not isinstance(budget_value, int)
        ):
            raise ValueError("validated artifact identity has an invalid runtime type")
        destination = project_root / "results" / dataset / backbone / f"n{budget_value}" / path.name
        if destination in destinations:
            raise ValueError(f"duplicate artifact destination: {destination}")
        destinations.add(destination)
        if destination.exists():
            if path.read_bytes() == destination.read_bytes():
                continue
            raise FileExistsError(
                "result already exists with different bytes; review and "
                f"choose a new tag: {destination}"
            )
        pending.append((path, destination))

    for source_path, destination in pending:
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(
            prefix="." + destination.name + ".", dir=destination.parent
        )
        try:
            with os.fdopen(fd, "wb") as stream, source_path.open("rb") as input_stream:
                shutil.copyfileobj(input_stream, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return len(pending)


def main(argv: list[str] | None = None) -> int:
    """Validate workflow arguments and stage the selected artifact directory.

    Args:
        argv: Optional argument list used by tests; defaults to process args.

    Returns:
        Zero after validated results have been staged.

    Raises:
        SystemExit: Through argparse after an invalid artifact or CLI failure.

    Notes:
        This command is intended for the GitHub Actions upload collector and
        does not alter branch protection, repository settings, or source files.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", nargs="?", type=Path, default=Path("/tmp/artifacts"))
    parser.add_argument(
        "--destination-root",
        type=Path,
        default=PROJECT_ROOT,
        help="repository root that receives validated results/ files",
    )
    parser.add_argument(
        "--implementation-revision",
        type=str,
        default=None,
        help="require provenance to identify this exact implementation checkout",
    )
    parser.add_argument(
        "--parent-revision",
        type=str,
        default=None,
        help="require provenance to identify this exact research workflow commit",
    )
    args = parser.parse_args(argv)
    try:
        count = merge_artifacts(
            args.artifact_dir,
            project_root=args.destination_root,
            expected_implementation_revision=args.implementation_revision,
            expected_parent_revision=args.parent_revision,
        )
    except (FileExistsError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"validated and staged {count} result files under results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
