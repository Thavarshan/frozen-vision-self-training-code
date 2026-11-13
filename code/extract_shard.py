#!/usr/bin/env python3
"""Extract feature-cache shards and combine them with exact coverage checks.

Sharding lets separate workers process fixed contiguous ranges while keeping
the final cache byte contract identical to ordinary extraction. Each temporary
shard records its interval, labels, model identity, and source revision; the
combiner verifies contiguous coverage and common provenance before committing
the train/test cache.

Notes:
    Extraction can load datasets and pretrained weights, so this command is a
    manually dispatched workflow utility. Unit tests use tiny synthetic shards
    and a mocked dataset loader and never invoke the extractor.
"""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple, cast

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssl_lib.backbones import BACKBONES, load_backbone  # noqa: E402
from ssl_lib.datasets import get_dataset, load_pil  # noqa: E402
from ssl_lib.extract import DATASETS, write_cache  # noqa: E402
from ssl_lib.provenance import source_identity, workflow_context_identity  # noqa: E402
from ssl_lib.types import (
    BackboneName,
    DatasetBundle,
    DatasetName,
    FloatArray,
    IntArray,
    ModelProvenance,
    WorkflowContext,
)


class ExtractOptions(NamedTuple):
    """Validated inputs required to create one contiguous feature shard.

    Notes:
        Options are assembled after argparse has enforced registry choices and
        numeric ranges. The output directory is created by the extraction call.
    """

    dataset: DatasetName
    backbone: BackboneName
    shard: int
    num_shards: int
    batch_size: int
    out: Path
    orchestrator_revision: str | None = None


class CombineOptions(NamedTuple):
    """Validated inputs required to combine one shard directory.

    Notes:
        The dataset loader supplies expected sample ordering and labels; shard
        metadata then must cover those exact positions before a cache is written.
    """

    dataset: DatasetName
    backbone: BackboneName
    combine: Path
    orchestrator_revision: str | None = None


class ShardArrays(NamedTuple):
    """Return arrays and common provenance from a verified shard collection.

    Notes:
        Feature and label arrays align positionally and cover one full dataset
        split; provenance is shared by every shard in the collection.
    """

    features: FloatArray
    labels: IntArray
    model: ModelProvenance
    source: dict[str, object]


def shard_bounds(n: int, shard: int, num_shards: int) -> tuple[int, int]:
    """Calculate one shard's half-open interval in a complete sample range.

    Args:
        n: Total number of examples to divide.
        shard: Zero-based shard index.
        num_shards: Number of requested shards.

    Returns:
        Inclusive start and exclusive stop indices for this shard.

    Raises:
        ValueError: If the sample count, shard index, or shard count is invalid.

    Notes:
        Ceiling division assigns at most one extra example to early shards and
        clamps empty ranges when there are more shards than examples.
    """
    if n < 0 or num_shards < 1 or not 0 <= shard < num_shards:
        raise ValueError("n must be non-negative and shard must be in [0, num_shards)")
    per = (n + num_shards - 1) // num_shards
    return min(shard * per, n), min((shard + 1) * per, n)


def _atomic_shard(
    path: Path,
    *,
    features: FloatArray,
    labels: IntArray,
    lo: int,
    hi: int,
    model_provenance: ModelProvenance,
    source: dict[str, object],
) -> None:
    """Atomically persist one compressed shard and its provenance metadata.

    Args:
        path: Destination NPZ path for the contiguous sample range.
        features: Finite feature matrix shaped ``[hi - lo, feature_dim]``.
        labels: Integer labels shaped ``[hi - lo]``.
        lo: Inclusive first source sample index.
        hi: Exclusive end of the source sample interval.
        model_provenance: Loaded-model descriptor and state hash.
        source: Source revision record captured for this extraction process.

    Returns:
        ``None`` after the NPZ has been flushed and atomically renamed.

    Raises:
        OSError: If the temporary shard cannot be written or moved.

    Notes:
        Bounds, model identity, and source metadata are stored alongside arrays
        so the combiner can reject gaps, overlaps, or mixed-model shard sets.
    """
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(
                stream,
                features=features,
                labels=labels,
                lo=np.asarray(lo, dtype=np.int64),
                hi=np.asarray(hi, dtype=np.int64),
                model_provenance=np.asarray(json.dumps(model_provenance, sort_keys=True)),
                source=np.asarray(json.dumps(source, sort_keys=True)),
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def extract(options: ExtractOptions) -> None:
    """Extract the requested train and test sample intervals to shard files.

    Args:
        options: Validated dataset, encoder, range, batch-size, and output inputs.

    Returns:
        ``None`` after both split shard files have been written.

    Raises:
        ValueError: If shard settings or sample data violate array contracts.
        OSError: If data, weights, or destination files cannot be accessed.

    Notes:
        Image batches run under ``torch.no_grad`` on CPU to keep shards portable.
        Sample order is preserved so shard labels align with the canonical
        dataset loader order during later combination.
    """
    data: DatasetBundle = get_dataset(options.dataset)
    embed, transform, dim, model_provenance = load_backbone(
        options.backbone, torch.device("cpu"), with_provenance=True
    )
    source = source_identity()
    if options.orchestrator_revision is not None:
        implementation_revision = source.get("git_revision")
        if not isinstance(implementation_revision, str):
            raise ValueError("workflow provenance requires a checked-out implementation revision")
        source["workflow_context"] = workflow_context_identity(
            options.orchestrator_revision, implementation_revision
        )
    out = options.out
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        if split == "train":
            items, labels = data["train_items"], data["train_labels"]
        else:
            items, labels = data["test_items"], data["test_labels"]
        lo, hi = shard_bounds(len(items), options.shard, options.num_shards)
        feature_parts: list[FloatArray] = []
        for start in range(lo, hi, options.batch_size):
            batch = [
                transform(load_pil(item))
                for item in items[start : min(start + options.batch_size, hi)]
            ]
            with torch.no_grad():
                batch_features = embed(torch.stack(batch)).float().cpu().numpy()
                feature_parts.append(cast(FloatArray, batch_features))
            print(
                f"[{split}] {min(start + options.batch_size, hi) - lo}/{hi - lo}",
                flush=True,
            )
        if feature_parts:
            features = cast(FloatArray, np.concatenate(feature_parts, axis=0))
        else:
            features = np.zeros((0, dim), dtype=np.float32)
        _atomic_shard(
            out / f"{split}_shard{options.shard:03d}.npz",
            features=features,
            labels=labels[lo:hi],
            lo=lo,
            hi=hi,
            model_provenance=model_provenance,
            source=source,
        )
    print(f"shard {options.shard}/{options.num_shards} done")


def _combine_split(
    src: Path,
    split: str,
    expected_items: list[np.ndarray | str],
    expected_labels: IntArray,
    feature_dim: int,
) -> ShardArrays:
    """Validate and concatenate all shard files for one dataset split.

    Args:
        src: Directory containing split-specific shard NPZ files.
        split: Either ``train`` or ``test``.
        expected_items: Current loader's ordered samples for this split.
        expected_labels: Current loader's integer labels in matching order.
        feature_dim: Registered output feature width.

    Returns:
        Concatenated features and labels plus common model/source identity.

    Raises:
        ValueError: If files are missing, malformed, overlapping, gapped, or
            disagree with the dataset labels or each other's provenance.
        OSError: If a shard file cannot be read.

    Notes:
        Shards must start at the previous exclusive end and finish at the exact
        dataset length. This prevents duplicate samples and silent omissions.
    """
    files = sorted(src.glob(f"{split}_shard*.npz"), key=lambda path: path.name)
    if not files:
        raise ValueError(f"{split}: no shard files found in {src}")
    cursor = 0
    features_parts: list[FloatArray] = []
    labels_parts: list[IntArray] = []
    common_model: ModelProvenance | None = None
    common_source: dict[str, object] | None = None
    for path in files:
        if path.is_symlink():
            raise ValueError(f"{split}: refusing symlink shard {path.name}")
        try:
            with np.load(path, allow_pickle=False) as shard:
                required = {"features", "labels", "lo", "hi", "model_provenance", "source"}
                if set(shard.files) != required:
                    raise ValueError(f"{path.name}: unexpected shard fields")
                # NPZ's archive API is dynamic; subsequent checks establish
                # numeric dtypes and the sample/feature dimensions.
                features = cast(FloatArray, shard["features"])
                labels = cast(IntArray, shard["labels"])
                lo, hi = int(shard["lo"]), int(shard["hi"])
                raw_model: object = json.loads(str(shard["model_provenance"].item()))
                raw_source: object = json.loads(str(shard["source"].item()))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"{split}: invalid shard {path}: {exc}") from exc
        if lo != cursor or hi < lo or hi > len(expected_items):
            raise ValueError(
                f"{split}: expected contiguous shard beginning at {cursor}; got [{lo}, {hi})"
            )
        if features.ndim != 2 or features.shape != (hi - lo, feature_dim):
            raise ValueError(f"{path.name}: feature shape does not match shard bounds")
        if not np.issubdtype(features.dtype, np.floating) or not np.isfinite(features).all():
            raise ValueError(f"{path.name}: features must be finite floating-point values")
        if (
            labels.ndim != 1
            or len(labels) != hi - lo
            or not np.issubdtype(labels.dtype, np.integer)
        ):
            raise ValueError(f"{path.name}: labels do not match shard bounds")
        if not np.array_equal(labels, expected_labels[lo:hi]):
            raise ValueError(f"{path.name}: label order differs from the current dataset loader")
        if not isinstance(raw_model, dict) or not isinstance(raw_source, dict):
            raise ValueError(f"{path.name}: provenance fields must be JSON objects")
        model = cast(ModelProvenance, raw_model)
        source = cast(dict[str, object], raw_source)
        if common_model is None:
            common_model, common_source = model, source
        elif model != common_model or source != common_source:
            raise ValueError(f"{path.name}: model or source provenance differs between shards")
        features_parts.append(features)
        labels_parts.append(labels)
        cursor = hi
    if cursor != len(expected_items):
        raise ValueError(f"{split}: shards cover {cursor} of {len(expected_items)} examples")
    if common_model is None or common_source is None:
        raise ValueError(f"{split}: no model/source provenance was recorded")
    return ShardArrays(
        cast(FloatArray, np.concatenate(features_parts, axis=0)),
        cast(IntArray, np.concatenate(labels_parts)),
        common_model,
        common_source,
    )


def combine(options: CombineOptions) -> Path:
    """Combine train and test shard sets and commit a validated feature cache.

    Args:
        options: Validated dataset, encoder, and source directory.

    Returns:
        Canonical feature cache directory created by ``write_cache``.

    Raises:
        ValueError: If either split lacks exact coverage or shared provenance.
        OSError: If shard, dataset, or destination files cannot be accessed.

    Notes:
        Cache creation is delegated to the same writer used by ordinary
        extraction, preserving the schema, checksums, and atomic file behavior.
    """
    src = options.combine
    if not src.is_dir():
        raise ValueError(f"shard directory does not exist: {src}")
    data: DatasetBundle = get_dataset(options.dataset)
    feature_dim = BACKBONES[options.backbone]["dim"]
    arrays: dict[str, tuple[FloatArray, IntArray]] = {}
    model_provenance: ModelProvenance | None = None
    source: dict[str, object] | None = None
    for split in ("train", "test"):
        if split == "train":
            items, labels_expected = data["train_items"], data["train_labels"]
        else:
            items, labels_expected = data["test_items"], data["test_labels"]
        combined = _combine_split(src, split, items, labels_expected, feature_dim)
        features, labels = combined.features, combined.labels
        shard_model, shard_source = combined.model, combined.source
        if model_provenance is None:
            model_provenance, source = shard_model, shard_source
        elif model_provenance != shard_model or source != shard_source:
            raise ValueError("train and test shards have different model/source provenance")
        arrays[split] = (features, labels)
        print(f"{split}: {features.shape}")

    if model_provenance is None or source is None:
        raise ValueError("shards lack shared model and source provenance")
    if model_provenance.get("manifest") is None:
        raise ValueError("shards lack a model provenance manifest")
    workflow_context: WorkflowContext | None = None
    if options.orchestrator_revision is not None:
        implementation_revision = source.get("git_revision")
        if not isinstance(implementation_revision, str):
            raise ValueError("shards lack a checked-out implementation revision")
        workflow_context = workflow_context_identity(
            options.orchestrator_revision, implementation_revision
        )
        if source.get("workflow_context") != workflow_context:
            raise ValueError("shard workflow context does not match requested repository revisions")
    model_provenance["shard_extraction_source"] = source
    out = write_cache(
        options.dataset,
        options.backbone,
        arrays["train"][0],
        arrays["train"][1],
        arrays["test"][0],
        arrays["test"][1],
        data["class_names"],
        model_provenance=model_provenance,
        extraction_device=torch.device("cpu"),
        workflow_context=workflow_context,
    )
    print(f"combined cache -> {out}")
    return out


def main() -> None:
    """Parse shard extraction or combination inputs and invoke the operation.

    Returns:
        ``None`` after the requested shard files or combined cache are created.

    Raises:
        SystemExit: Through argparse for invalid identifiers or shard settings.
        ValueError: If the selected source files do not satisfy shard contracts.

    Notes:
        Argument choices and numeric bounds are validated before typed option
        records are built. Extraction may download data or weights; combination
        reads existing shards and the dataset's labels to check their ordering.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--backbone", required=True, choices=sorted(BACKBONES))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("/tmp/shards"))
    parser.add_argument(
        "--orchestrator-revision",
        type=str,
        default=None,
        help="40-character parent repository commit that dispatched this operation",
    )
    parser.add_argument(
        "--combine",
        type=Path,
        default=None,
        help="combine shards from this directory instead of extracting",
    )
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be in [0, --num-shards)")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.orchestrator_revision is not None and not re.fullmatch(
        r"[0-9a-f]{40}", args.orchestrator_revision
    ):
        parser.error("--orchestrator-revision must be a lowercase 40-character Git commit SHA")
    # argparse choices are the runtime validation boundary for both Literal IDs.
    dataset = cast(DatasetName, args.dataset)
    backbone = cast(BackboneName, args.backbone)
    if args.combine:
        combine(CombineOptions(dataset, backbone, args.combine, args.orchestrator_revision))
    else:
        extract(
            ExtractOptions(
                dataset,
                backbone,
                args.shard,
                args.num_shards,
                args.batch_size,
                args.out,
                args.orchestrator_revision,
            )
        )


if __name__ == "__main__":
    main()
