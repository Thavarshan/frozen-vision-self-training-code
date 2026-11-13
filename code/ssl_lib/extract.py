"""Create, validate, and load frozen image-feature caches.

The extraction boundary converts dataset-specific image collections into
two-dimensional floating-point features. Each cache is written atomically and
paired with checksums, model identity, transform metadata, and source details
so later experiment runs can establish which exact inputs they consumed.

Notes:
    Cache arrays use ``[sample, feature]`` and ``[sample]`` layouts. External
    JSON and NPZ content is treated as untrusted until runtime validation has
    checked its keys, types, dimensions, labels, and cryptographic digests.
"""

import json
import os
import platform
import re
import tempfile
import warnings
from collections.abc import Sequence
from importlib import metadata as package_metadata
from pathlib import Path
from typing import cast

import numpy as np
import torch

from .backbones import BACKBONES, TRANSFORM_DESC, load_backbone
from .datasets import get_dataset, load_pil
from .provenance import (
    atomic_json,
    canonical_hash,
    digest_file,
    source_identity,
    workflow_context_identity,
)
from .types import (
    BackboneName,
    CacheValidation,
    DatasetBundle,
    DatasetName,
    Embedding,
    FeatureBatch,
    FloatArray,
    ImageTransform,
    IntArray,
    ModelProvenance,
    WorkflowContext,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
FEATURES_ROOT: Path = PROJECT_ROOT / "data" / "features"
DATASETS: set[DatasetName] = {"cifar10", "cifar100", "eurosat", "cub200"}
HASH_PATTERN: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")


def cache_dir(dataset: DatasetName, backbone: BackboneName) -> Path:
    """Return the canonical directory for one dataset and frozen encoder.

    Args:
        dataset: Registered dataset identifier.
        backbone: Registered feature encoder identifier.

    Returns:
        Cache directory below ``data/features``.

    Raises:
        ValueError: If either identifier is absent from its registry.

    Notes:
        This function only computes a path; it does not create directories.
    """
    if dataset not in DATASETS or backbone not in BACKBONES:
        raise ValueError(f"Unknown dataset/backbone: {dataset!r}/{backbone!r}")
    return FEATURES_ROOT / dataset / backbone


def _version(name: str) -> str | None:
    """Look up an installed package version without making it a requirement.

    Args:
        name: Distribution name understood by ``importlib.metadata``.

    Returns:
        Installed version string, or ``None`` if that optional package is absent.

    Notes:
        Version collection is descriptive provenance and never installs a
        package or changes the active environment.
    """
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return None


def _model_manifest(backbone: BackboneName) -> dict[str, object]:
    """Load the approved static descriptor for one registered backbone.

    Args:
        backbone: Registry key whose descriptor should be loaded.

    Returns:
        JSON object describing architecture, weights, input preprocessing,
        and the known source revision.

    Raises:
        OSError: If the committed provenance file cannot be read.
        ValueError: If its JSON root or backbone entry is malformed.

    Notes:
        This descriptor is checked against the loaded model record before a
        cache can be written or reused.
    """
    path = PROJECT_ROOT / "code" / "model_provenance.json"
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("model provenance root must be a JSON object")
    backbones = raw.get("backbones")
    if not isinstance(backbones, dict):
        raise ValueError("model provenance must contain a backbones object")
    descriptor = backbones.get(backbone)
    if not isinstance(descriptor, dict):
        raise ValueError(f"model provenance has no descriptor for {backbone}")
    return cast(dict[str, object], descriptor)


def _atomic_npz(path: Path, features: FloatArray, labels: IntArray) -> None:
    """Persist a compressed feature/label pair using an atomic replacement.

    Args:
        path: Destination ``.npz`` path.
        features: Finite floating array shaped ``[sample, feature]``.
        labels: Integer label array shaped ``[sample]``.

    Returns:
        ``None`` after the file has been flushed and renamed into place.

    Raises:
        OSError: If the temporary file cannot be written or moved.

    Notes:
        The temporary is created in the destination directory so ``os.replace``
        remains an atomic same-filesystem operation. A failed write removes the
        temporary file and leaves the previous cache file intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, features=features, labels=labels)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _validate_arrays(
    features: FloatArray, labels: IntArray, dim: int, class_count: int, name: str
) -> None:
    """Check cached feature and label arrays against the dataset contract.

    Args:
        features: Candidate floating-point matrix shaped ``[sample, dim]``.
        labels: Candidate integer vector aligned with the feature rows.
        dim: Expected frozen representation width.
        class_count: Number of valid zero-based class identifiers.
        name: Split name used to make validation errors actionable.

    Returns:
        ``None`` when all structural and value checks pass.

    Raises:
        ValueError: If shapes, dtypes, finite values, or label ranges are invalid.

    Notes:
        Dimensional relationships are validated dynamically because NumPy's
        ordinary ``NDArray`` annotations cannot encode runtime sizes.
    """
    if features.ndim != 2 or features.shape[1] != dim:
        raise ValueError(f"{name}: expected [N,{dim}] features; got {features.shape}")
    if len(features) == 0:
        raise ValueError(f"{name}: cache split is empty")
    if labels.ndim != 1 or len(features) != len(labels):
        raise ValueError(f"{name}: labels must be one-dimensional and align with features")
    if not np.issubdtype(features.dtype, np.floating) or not np.isfinite(features).all():
        raise ValueError(f"{name}: features must be finite floating-point values")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name}: labels must be integers")
    if np.any(labels < 0) or np.any(labels >= class_count):
        raise ValueError(f"{name}: labels fall outside the recorded class range")


def write_cache(
    dataset: DatasetName,
    backbone: BackboneName,
    train_features: FloatArray,
    train_labels: IntArray,
    test_features: FloatArray,
    test_labels: IntArray,
    class_names: Sequence[str],
    *,
    model_provenance: ModelProvenance,
    extraction_device: torch.device,
    workflow_context: WorkflowContext | None = None,
) -> Path:
    """Write feature arrays and a checksum manifest to the canonical cache.

    Args:
        dataset: Dataset whose samples were embedded.
        backbone: Frozen encoder that produced the feature matrices.
        train_features: Training representations shaped ``[N_train, dim]``.
        train_labels: Training class indices shaped ``[N_train]``.
        test_features: Test representations shaped ``[N_test, dim]``.
        test_labels: Test class indices shaped ``[N_test]``.
        class_names: Ordered class-name list corresponding to integer labels.
        model_provenance: Descriptor and hash returned by the loaded model.
        extraction_device: Device used to compute the embeddings.
        workflow_context: Optional parent and implementation revisions for
            workflow-dispatched cache creation.

    Returns:
        Directory containing the two NPZ files and metadata JSON.

    Raises:
        ValueError: If class names, loaded-model identity, or array contents
            differ from the declared cache contract.
        OSError: If an array or metadata file cannot be committed.

    Notes:
        Both splits are validated before any files are replaced. The metadata
        records array checksums, label identities, software versions, source
        identity, and loaded-model state hash for later integrity validation.
        Workflow context is additive and omitted for ordinary local extraction.
    """
    out = cache_dir(dataset, backbone)
    class_names = list(class_names)
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("class_names must be a non-empty list of unique names")
    if not isinstance(model_provenance, dict):
        raise ValueError("loaded-model provenance is required to create a cache")
    model_hash = model_provenance.get("model_state_sha256")
    if not isinstance(model_hash, str) or not HASH_PATTERN.fullmatch(model_hash):
        raise ValueError("loaded-model provenance must include a SHA-256 state hash")
    expected_model = _model_manifest(backbone)
    if model_provenance.get("manifest") != expected_model:
        raise ValueError("loaded model provenance differs from code/model_provenance.json")

    arrays: dict[str, tuple[FloatArray, IntArray]] = {
        # Runtime validation below checks that callers supplied the declared
        # dtypes; casts express the already-validated array interface to mypy.
        "train": (
            cast(FloatArray, np.asarray(train_features)),
            cast(IntArray, np.asarray(train_labels)),
        ),
        "test": (
            cast(FloatArray, np.asarray(test_features)),
            cast(IntArray, np.asarray(test_labels)),
        ),
    }
    dim = BACKBONES[backbone]["dim"]
    for split, (features, labels) in arrays.items():
        _validate_arrays(features, labels, dim, len(class_names), split)
    out.mkdir(parents=True, exist_ok=True)
    for split, (features, labels) in arrays.items():
        _atomic_npz(out / f"{split}.npz", features, labels)

    meta = {
        "schema_version": 2,
        "dataset": dataset,
        "dataset_version": None,
        "dataset_version_note": (
            "Source dataset revision/checksum was not recorded by the historical protocol."
        ),
        "dataset_source": "Caltech Data" if dataset == "cub200" else "torchvision",
        "backbone": backbone,
        "model": model_provenance,
        "feature_dim": dim,
        "transform": TRANSFORM_DESC,
        "normalization": expected_model,
        "sample_order": "dataset loader order at extraction time",
        "sample_labels_sha256": {
            split: canonical_hash(labels.tolist()) for split, (_, labels) in arrays.items()
        },
        "n_train": len(arrays["train"][1]),
        "n_test": len(arrays["test"][1]),
        "num_classes": len(class_names),
        "class_names": class_names,
        "splits": {
            split: {
                "count": len(labels),
                "feature_dtype": str(features.dtype),
                "label_dtype": str(labels.dtype),
                "sha256": digest_file(out / f"{split}.npz"),
            }
            for split, (features, labels) in arrays.items()
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "torchvision": _version("torchvision"),
            "numpy": str(np.__version__),
            "open_clip_torch": _version("open_clip_torch"),
            "device": str(extraction_device),
        },
        "source": source_identity(),
    }
    if workflow_context is not None:
        meta["workflow_context"] = dict(workflow_context)
    atomic_json(out / "meta.json", meta)
    return out


def _json_object(value: object, context: str) -> dict[str, object]:
    """Validate and narrow one JSON object with string keys.

    Args:
        value: Parsed value from an untrusted JSON document.
        context: Human-readable location included in validation failures.

    Returns:
        Dictionary mapping string keys to JSON-compatible values.

    Raises:
        ValueError: If the value is not an object with string keys.

    Notes:
        JSON parsing produces dynamically typed values. This helper is the
        common runtime boundary before those objects enter typed cache logic.
    """
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be an object with string keys")
    return cast(dict[str, object], value)


def validate_cache(
    dataset: DatasetName, backbone: BackboneName, allow_legacy: bool = False
) -> CacheValidation:
    """Validate cache bytes, metadata, compatibility, and recorded provenance.

    Args:
        dataset: Requested registered dataset identifier.
        backbone: Requested registered frozen encoder identifier.
        allow_legacy: Explicitly permit structural-only validation of schemas
            that predate checksums and loaded-model identity.

    Returns:
        Validated metadata, a legacy marker, and a content-derived fingerprint.

    Raises:
        ValueError: If files are missing, malformed, incompatible, or corrupted.
        OSError: Wrapped as ``ValueError`` when a cache file cannot be read.

    Notes:
        Normal schema-2 caches require checksums and matching model/transform
        descriptors. Legacy caches receive only structural checks and generate
        a warning because their original provenance cannot be reconstructed.
    """
    out = cache_dir(dataset, backbone)
    files = {split: out / f"{split}.npz" for split in ("train", "test")}
    meta_path = out / "meta.json"
    if not meta_path.is_file() or not all(path.is_file() for path in files.values()):
        raise ValueError(f"Incomplete cache at {out}; expected train.npz, test.npz and meta.json")
    try:
        raw_meta: object = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = _json_object(raw_meta, "metadata")
        if meta.get("dataset") != dataset or meta.get("backbone") != backbone:
            raise ValueError("dataset or backbone does not match request")
        dim = BACKBONES[backbone]["dim"]
        if meta.get("feature_dim") != dim or meta.get("transform") != TRANSFORM_DESC:
            raise ValueError("feature dimension or preprocessing is incompatible")
        schema = meta.get("schema_version")
        legacy = schema != 2
        if schema not in (None, 1, 2):
            raise ValueError(f"unsupported cache schema version: {schema}")
        if legacy and not allow_legacy:
            raise ValueError(
                "legacy cache lacks integrity/provenance metadata; "
                "pass --allow-legacy-cache to inspect and reuse explicitly"
            )
        if legacy:
            warnings.warn(
                f"Legacy cache {out} has no content checksums or loaded-model state hash; "
                "structural validation cannot establish original provenance",
                RuntimeWarning,
            )
        else:
            expected_model = _model_manifest(backbone)
            model = _json_object(meta.get("model"), "model metadata")
            if model.get("manifest") != expected_model:
                raise ValueError(
                    "recorded model descriptor differs from current model provenance manifest"
                )
            if not HASH_PATTERN.fullmatch(str(model.get("model_state_sha256", ""))):
                raise ValueError("recorded model state hash is missing or malformed")
            if meta.get("normalization") != expected_model:
                raise ValueError(
                    "normalization metadata differs from the model provenance manifest"
                )
            class_names = meta.get("class_names")
            if (
                not isinstance(class_names, list)
                or not class_names
                or not all(isinstance(name, str) for name in class_names)
            ):
                raise ValueError("class_names must be a non-empty list")
            if len(set(class_names)) != len(class_names):
                raise ValueError("class_names contains duplicates")
            if meta.get("num_classes") != len(class_names):
                raise ValueError("class metadata count mismatch")
            if "workflow_context" in meta:
                context = _json_object(meta.get("workflow_context"), "workflow context")
                parent_revision = context.get("parent_repository_revision")
                implementation_revision = context.get("implementation_repository_revision")
                if not isinstance(parent_revision, str) or not isinstance(
                    implementation_revision, str
                ):
                    raise ValueError("workflow context revisions must be strings")
                expected_context = workflow_context_identity(
                    parent_revision, implementation_revision
                )
                if context != expected_context:
                    raise ValueError("workflow context contains unexpected fields")
                source = _json_object(meta.get("source"), "source metadata")
                if source.get("git_revision") != implementation_revision:
                    raise ValueError(
                        "workflow implementation revision differs from cache source revision"
                    )

        for split, path in files.items():
            splits_value = meta.get("splits", {})
            splits = _json_object(splits_value, "split metadata") if not legacy else {}
            info = _json_object(splits.get(split), f"{split} metadata") if not legacy else None
            if not legacy:
                if info is None:
                    raise ValueError(f"{split}: checksum metadata is missing or malformed")
                checksum = info.get("sha256")
                if not isinstance(checksum, str) or not HASH_PATTERN.fullmatch(checksum):
                    raise ValueError(f"{split}: checksum metadata is missing or malformed")
                if digest_file(path) != checksum:
                    raise ValueError(f"{split}: content checksum mismatch")
            with np.load(path, allow_pickle=False) as data:
                if set(data.files) != {"features", "labels"}:
                    raise ValueError(f"{split}: expected only features and labels arrays")
                # NumPy's NPZ lazy archive interface is dynamically typed; the
                # following validator establishes these array contracts.
                features = cast(FloatArray, data["features"])
                labels = cast(IntArray, data["labels"])
            classes = meta.get("num_classes")
            if classes is None and legacy:
                legacy_names = meta.get("class_names", [])
                classes = len(legacy_names) if isinstance(legacy_names, list) else 0
            if not isinstance(classes, int) or isinstance(classes, bool) or classes < 1:
                raise ValueError(f"{split}: class count is missing or invalid")
            _validate_arrays(features, labels, dim, classes, split)
            if len(labels) != meta.get(f"n_{split}"):
                raise ValueError(f"{split}: recorded sample count mismatch")
            if not legacy:
                assert info is not None
                if (
                    info.get("count") != len(features)
                    or info.get("feature_dtype") != str(features.dtype)
                    or info.get("label_dtype") != str(labels.dtype)
                ):
                    raise ValueError(f"{split}: recorded count or dtype mismatch")
                label_hashes = _json_object(meta.get("sample_labels_sha256"), "sample-label hashes")
                if label_hashes.get(split) != canonical_hash(labels.tolist()):
                    raise ValueError(f"{split}: label identity hash mismatch")
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid cache {out}: {exc}") from exc

    return {
        "meta": meta,
        "legacy": legacy,
        "fingerprint": canonical_hash(
            {
                "dataset": dataset,
                "backbone": backbone,
                "meta_sha256": digest_file(meta_path),
                "train_sha256": digest_file(files["train"]),
                "test_sha256": digest_file(files["test"]),
            }
        ),
    }


def _extract_split(
    items: Sequence[np.ndarray | str],
    embed: Embedding,
    transform: ImageTransform,
    device: torch.device,
    batch_size: int,
    label: str,
) -> FloatArray:
    """Embed one ordered dataset split in bounded-size image batches.

    Args:
        items: Image arrays or paths, in the split's stable sample order.
        embed: Frozen encoder callable mapping image batches to feature rows.
        transform: Canonical image resize and normalization callable.
        device: Compute device used by the loaded encoder.
        batch_size: Maximum images moved through the encoder at once.
        label: Split name used in validation and progress diagnostics.

    Returns:
        CPU NumPy feature matrix shaped ``[len(items), feature_dimension]``.

    Raises:
        ValueError: If the batch size is invalid or the split is empty.

    Notes:
        No gradients are recorded. Batches are concatenated in source order,
        preserving label alignment and making cache generation deterministic
        for a fixed model, transform, and dataset ordering.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not items:
        raise ValueError(f"{label} dataset split is empty")
    feats = []
    for start in range(0, len(items), batch_size):
        batch = [transform(load_pil(item)) for item in items[start : start + batch_size]]
        tensors = torch.stack(batch).to(device)
        with torch.no_grad():
            output = embed(tensors)
        feats.append(output.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def extract_features(
    dataset: DatasetName,
    backbone: BackboneName,
    device: torch.device,
    batch_size: int = 128,
    force: bool = False,
    allow_legacy: bool = False,
) -> Path:
    """Create a frozen-feature cache or validate and reuse an existing one.

    Args:
        dataset: Registered source dataset.
        backbone: Registered frozen image encoder.
        device: Device used to load and execute the encoder.
        batch_size: Maximum image batch size during feature extraction.
        force: Recompute even when a valid cache already exists.
        allow_legacy: Permit structural-only validation when reusing old caches.

    Returns:
        Canonical cache directory for the requested dataset and encoder.

    Raises:
        ValueError: If cache metadata or extracted arrays violate the contract.
        OSError: If source data, model weights, or cache files cannot be read.

    Notes:
        This operation can download datasets and pretrained checkpoints when
        those assets are absent locally. CI uses synthetic arrays and mocks the
        loader instead of invoking this network-capable entrypoint.
    """
    out = cache_dir(dataset, backbone)
    if not force and any((out / name).exists() for name in ("train.npz", "test.npz", "meta.json")):
        validate_cache(dataset, backbone, allow_legacy=allow_legacy)
        print(f"{dataset}/{backbone}: validated cache exists, skipping.")
        return out

    data: DatasetBundle = get_dataset(dataset)
    embed, transform, dim, model_info = load_backbone(backbone, device, with_provenance=True)
    print(f"Extracting {dataset} features with {backbone} ({dim}-d) ...")
    train_features = _extract_split(
        data["train_items"], embed, transform, device, batch_size, "train"
    )
    test_features = _extract_split(data["test_items"], embed, transform, device, batch_size, "test")
    write_cache(
        dataset,
        backbone,
        train_features,
        data["train_labels"],
        test_features,
        data["test_labels"],
        data["class_names"],
        model_provenance=model_info,
        extraction_device=device,
    )
    print(f"Cached {dataset}/{backbone}: train {train_features.shape}, test {test_features.shape}")
    return out


def load_features(
    dataset: DatasetName, backbone: BackboneName, allow_legacy: bool = False
) -> FeatureBatch:
    """Load validated train/test feature arrays from a local cache.

    Args:
        dataset: Registered dataset whose cache should be loaded.
        backbone: Registered encoder whose cache should be loaded.
        allow_legacy: Explicitly allow a structurally valid legacy cache.

    Returns:
        Feature arrays, class names, feature dimension, and cache provenance.

    Raises:
        ValueError: If any cache artifact fails validation.
        OSError: If an NPZ archive cannot be read after metadata validation.

    Notes:
        This function never downloads data or model weights. Runtime validation
        establishes the array dimensions and integer/floating dtypes before the
        cache values are returned to the experiment runner.
    """
    provenance = validate_cache(dataset, backbone, allow_legacy=allow_legacy)
    cache = cache_dir(dataset, backbone)
    with (
        np.load(cache / "train.npz", allow_pickle=False) as train,
        np.load(cache / "test.npz", allow_pickle=False) as test,
    ):
        metadata = provenance["meta"]
        # validate_cache checked the presence and types of these metadata
        # values; explicit casts bridge the maintained legacy JSON schema.
        return {
            "X_train": cast(FloatArray, train["features"]),
            "y_train": cast(IntArray, train["labels"]),
            "X_test": cast(FloatArray, test["features"]),
            "y_test": cast(IntArray, test["labels"]),
            "class_names": cast(list[str], metadata["class_names"]),
            "feature_dim": cast(int, metadata["feature_dim"]),
            "cache_provenance": provenance,
        }
