"""Dataset loaders and the split protocol.

Split protocol (documented in the training guides):
- val/test splits are fixed with RandomState(0) and saved to
  results/splits/{dataset}.json (committed to git).
- the labeled subset at each budget is drawn with the RUN seed, so
  multi-seed variance includes label-selection variance.
"""

import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from .provenance import atomic_json, digest_file
from .types import DatasetBundle, DatasetName, IntArray
from .vision import load_torchvision

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
SPLITS_DIR: Path = PROJECT_ROOT / "results" / "splits"

CUB_URL: str = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"

# val images per class, taken from the test pool with RandomState(0)
VAL_PER_CLASS: dict[DatasetName, int] = {
    "cifar10": 100,
    "cifar100": 10,
    "eurosat": 100,
    "cub200": 2,
}


def load_pil(item: np.ndarray | str) -> Image.Image:
    """Convert one in-memory image or path into an RGB PIL image.

    Args:
        item: HWC image array from CIFAR or a filesystem path for other data.

    Returns:
        PIL image in RGB mode.

    Raises:
        OSError: If a path cannot be opened as an image.
        ValueError: If an array cannot be converted to an image.

    Notes:
        Path items are decoded lazily so image datasets do not all need to be
        resident in memory before feature extraction.
    """
    if isinstance(item, np.ndarray):
        return Image.fromarray(item)
    return Image.open(item).convert("RGB")


def _stratified_take(
    labels: IntArray, per_class: int, rng: np.random.RandomState
) -> tuple[IntArray, IntArray]:
    """Take a fixed number of examples per class and return remaining rows.

    Args:
        labels: One-dimensional integer target vector indexed by sample.
        per_class: Number of observations selected from every class.
        rng: RandomState controlling the historical class-wise shuffle.

    Returns:
        Pair of one-dimensional selected and remaining source-index arrays.

    Raises:
        ValueError: If labels are invalid or a class is undersized.

    Notes:
        Each class is shuffled independently through one shared generator, so
        class traversal order is part of deterministic split reproduction.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if not isinstance(per_class, (int, np.integer)) or per_class < 0:
        raise ValueError("per_class must be a non-negative integer")
    taken, rest = [], []
    for c in np.unique(labels):
        cls_idx = np.where(labels == c)[0]
        if len(cls_idx) < per_class:
            raise ValueError(f"class {c!r} has {len(cls_idx)} examples; needs {per_class}")
        rng.shuffle(cls_idx)
        taken.extend(cls_idx[:per_class])
        rest.extend(cls_idx[per_class:])
    return np.array(taken), np.array(rest)


def validate_partition(
    first: IntArray, second: IntArray, total: int, name: str
) -> tuple[IntArray, IntArray]:
    """Validate saved index arrays as a disjoint exhaustive partition.

    Args:
        first: Index vector for the first partition.
        second: Index vector for its complement.
        total: Expected number of source examples.
        name: Split name included in any validation error.

    Returns:
        Both input arrays normalized to one-dimensional ``int64`` arrays.

    Raises:
        ValueError: If indices are malformed, duplicated, out of range,
            overlapping, or incomplete.

    Notes:
        These checks protect fixed split membership from silent truncation,
        duplicate examples, and overlap between partitions.
    """
    arrays = []
    for label, values in (("first", first), ("second", second)):
        values = np.asarray(values)
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name}: {label} indices must be a one-dimensional integer array")
        values = values.astype(np.int64, copy=False)
        if np.any(values < 0) or np.any(values >= total):
            raise ValueError(f"{name}: {label} indices fall outside [0, {total})")
        if len(np.unique(values)) != len(values):
            raise ValueError(f"{name}: {label} indices contain duplicates")
        arrays.append(values)
    first, second = arrays
    if np.intersect1d(first, second, assume_unique=True).size:
        raise ValueError(f"{name}: partitions overlap")
    if len(first) + len(second) != total:
        raise ValueError(f"{name}: partitions cover {len(first) + len(second)} of {total} examples")
    return first, second


def _write_split(
    path: Path,
    key_a: str,
    values_a: IntArray | list[int],
    key_b: str,
    values_b: IntArray | list[int],
) -> None:
    """Write two index arrays through an atomic JSON replacement.

    Args:
        path: Destination for the saved split JSON.
        key_a: JSON key associated with the first index collection.
        values_a: First integer index sequence.
        key_b: JSON key associated with the second index collection.
        values_b: Second integer index sequence.

    Returns:
        ``None`` after the complete file replaces the destination.

    Raises:
        OSError: If the parent directory or temporary file cannot be written.

    Notes:
        The temporary file is created beside the destination and fsynced
        before ``os.replace`` to avoid partial split records.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(
                {key_a: np.asarray(values_a).tolist(), key_b: np.asarray(values_b).tolist()}, stream
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _validate_class_quota(indices: IntArray, labels: IntArray, per_class: int, name: str) -> None:
    """Require the selected validation indices to meet every class quota.

    Args:
        indices: Selected validation positions into ``labels``.
        labels: One-dimensional source-pool labels.
        per_class: Required number of validation examples per class.
        name: Split identifier included in an error message.

    Returns:
        ``None`` when every observed class meets the quota.

    Raises:
        ValueError: If any class count differs from the required quota.

    Notes:
        The same invariant is checked for both loaded and newly created splits.
    """
    counts = {
        cls: int(np.count_nonzero(np.asarray(labels)[indices] == cls)) for cls in np.unique(labels)
    }
    invalid = {cls: count for cls, count in counts.items() if count != per_class}
    if invalid:
        raise ValueError(
            f"{name}: expected {per_class} validation examples per class; got {invalid}"
        )


def budget_split(labels: IntArray, per_class: int, seed: int) -> tuple[IntArray, IntArray]:
    """Create a seed-specific labelled/unlabelled training partition.

    Args:
        labels: One-dimensional labels aligned with the full training pool.
        per_class: Positive count of labelled examples selected per class.
        seed: Non-negative experiment seed controlling within-class order.

    Returns:
        Labelled and unlabelled source indices as one-dimensional arrays.

    Raises:
        ValueError: If the budget, seed, labels, or class counts are invalid.

    Notes:
        Selection is stratified by class and uses the experiment seed, so
        label-selection variability is included across repeated runs.
    """
    if not isinstance(per_class, (int, np.integer)) or per_class <= 0:
        raise ValueError("per_class must be a positive integer")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.RandomState(seed)
    return _stratified_take(np.asarray(labels), per_class, rng)


def val_test_split(dataset: DatasetName, test_labels: IntArray) -> tuple[IntArray, IntArray]:
    """Load or create the fixed validation/test split from the test pool.

    Args:
        dataset: Registered dataset identifier that determines quota and path.
        test_labels: One-dimensional labels for the official test pool.

    Returns:
        Validation and held-out test positions in the official test pool.

    Raises:
        ValueError: If the saved split is malformed or class quotas do not match.
        OSError: If split indices cannot be read or saved.

    Notes:
        New splits use ``RandomState(0)`` and are saved under ``results/splits``
        so membership is stable across experiment seeds and machines.
    """
    if dataset not in VAL_PER_CLASS:
        raise ValueError(f"Unknown dataset: {dataset}")
    test_labels = np.asarray(test_labels)
    if test_labels.ndim != 1 or len(test_labels) == 0:
        raise ValueError("test_labels must be a non-empty one-dimensional array")
    path = SPLITS_DIR / f"{dataset}.json"
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            val_idx, test_idx = validate_partition(
                d["val_idx"], d["test_idx"], len(test_labels), dataset
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid saved split {path}: {exc}") from exc
        _validate_class_quota(val_idx, test_labels, VAL_PER_CLASS[dataset], dataset)
        return val_idx, test_idx
    rng = np.random.RandomState(0)
    val_idx, test_idx = _stratified_take(test_labels, VAL_PER_CLASS[dataset], rng)
    _validate_class_quota(val_idx, test_labels, VAL_PER_CLASS[dataset], dataset)
    _write_split(path, "val_idx", val_idx, "test_idx", test_idx)
    return val_idx, test_idx


def _eurosat_pool_split(labels: IntArray) -> tuple[IntArray, IntArray]:
    """Load or create EuroSAT's fixed stratified 80/20 data partition.

    Args:
        labels: One-dimensional labels for every EuroSAT sample.

    Returns:
        Disjoint training and held-out pool indices.

    Raises:
        ValueError: If labels or the saved partition fail validation.
        OSError: If the saved split cannot be read or written.

    Notes:
        EuroSAT has no official split in this pipeline. New indices use
        ``RandomState(0)`` and are committed for stable evaluation membership.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("EuroSAT labels must be a non-empty one-dimensional array")
    path = SPLITS_DIR / "eurosat_pool.json"
    if path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return validate_partition(d["train_idx"], d["pool_idx"], len(labels), "eurosat_pool")
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid saved EuroSAT split {path}: {exc}") from exc
    rng = np.random.RandomState(0)
    train_parts, pool_parts = [], []
    for c in np.unique(labels):
        cls_idx = np.where(labels == c)[0]
        rng.shuffle(cls_idx)
        n_train = int(round(0.8 * len(cls_idx)))
        train_parts.extend(cls_idx[:n_train])
        pool_parts.extend(cls_idx[n_train:])
    train_indices, pool_indices = np.array(train_parts), np.array(pool_parts)
    train_indices, pool_indices = validate_partition(
        train_indices, pool_indices, len(labels), "eurosat_pool"
    )
    _write_split(path, "train_idx", train_indices, "pool_idx", pool_indices)
    return train_indices, pool_indices


def _download_cub(root: Path) -> Path:
    """Download and safely extract CUB-200-2011 when it is not cached.

    Args:
        root: Dataset cache directory for the archive and extracted files.

    Returns:
        Path to the validated ``CUB_200_2011`` directory.

    Raises:
        OSError: If download, digest, metadata, or filesystem operations fail.
        RuntimeError: If safe tar extraction is unavailable in Python.
        ValueError: If required metadata files are absent after extraction.

    Notes:
        Provenance stores the locally computed archive digest without claiming
        that the upstream source published an independently verified checksum.
    """
    root.mkdir(parents=True, exist_ok=True)
    tgz = root / "CUB_200_2011.tgz"
    if not (root / "CUB_200_2011" / "images.txt").exists():
        if not tgz.exists():
            print(f"Downloading CUB-200-2011 (~1.1 GB) from {CUB_URL} ...")
            request = urllib.request.Request(
                CUB_URL, headers={"User-Agent": "dinov2-ssl-cifar research reproduction"}
            )
            fd, temporary = tempfile.mkstemp(prefix=".cub-download-", dir=root)
            try:
                with (
                    os.fdopen(fd, "wb") as output,
                    urllib.request.urlopen(request, timeout=60) as response,
                ):
                    shutil.copyfileobj(response, output)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, tgz)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        atomic_json(
            root / "dataset_provenance.json",
            {
                "dataset": "CUB-200-2011",
                "source_url": CUB_URL,
                "archive_sha256": digest_file(tgz),
                "archive_size_bytes": tgz.stat().st_size,
                "verification_note": "Locally computed digest; no upstream checksum is asserted.",
            },
        )
        print("Extracting CUB_200_2011.tgz ...")
        if not hasattr(tarfile, "data_filter"):
            raise RuntimeError("CUB archive extraction requires Python 3.10.12 or newer")
        with tarfile.open(tgz) as tf:
            tf.extractall(root, filter="data")
    required = ("images.txt", "image_class_labels.txt", "train_test_split.txt", "classes.txt")
    missing = [name for name in required if not (root / "CUB_200_2011" / name).is_file()]
    if missing:
        raise ValueError(f"CUB-200-2011 extraction is incomplete; missing {missing}")
    return root / "CUB_200_2011"


def get_dataset(name: DatasetName, root: Path | None = None) -> DatasetBundle:
    """Load one supported dataset into aligned training and test collections.

    Args:
        name: Registered dataset identifier.
        root: Optional dataset root; defaults to the repository data directory.

    Returns:
        Bundle of train/test items, integer labels, and class names.

    Raises:
        ValueError: If the dataset identifier is not registered.
        OSError: If dataset files cannot be read or downloaded.

    Notes:
        CIFAR items are arrays; EuroSAT and CUB items are filesystem paths.
        Items and labels are positionally aligned within each partition. This
        function can download datasets when local data is absent.
    """
    root = Path(root) if root else PROJECT_ROOT / "data"

    if name in ("cifar10", "cifar100"):
        vision = load_torchvision()
        cls = vision.datasets.CIFAR10 if name == "cifar10" else vision.datasets.CIFAR100
        train = cls(root=str(root / f"{name}_original"), train=True, download=True)
        test = cls(root=str(root / f"{name}_original"), train=False, download=True)
        return dict(
            train_items=list(train.data),
            train_labels=np.array(train.targets),
            test_items=list(test.data),
            test_labels=np.array(test.targets),
            class_names=list(train.classes),
        )

    if name == "eurosat":
        ds = load_torchvision().datasets.EuroSAT(root=str(root), download=True)
        paths = [s[0] for s in ds.samples]
        labels = np.array([s[1] for s in ds.samples])
        train_idx, pool_idx = _eurosat_pool_split(labels)
        return dict(
            train_items=[paths[i] for i in train_idx],
            train_labels=labels[train_idx],
            test_items=[paths[i] for i in pool_idx],
            test_labels=labels[pool_idx],
            class_names=list(ds.classes),
        )

    if name == "cub200":
        base = _download_cub(root / "cub200")
        img_dir = base / "images"
        ids, rel_paths = zip(
            *(line.split() for line in (base / "images.txt").read_text().splitlines())
        )
        cub_labels = {
            i: int(c) - 1
            for i, c in (
                line.split() for line in (base / "image_class_labels.txt").read_text().splitlines()
            )
        }
        is_train = {
            i: t == "1"
            for i, t in (
                line.split() for line in (base / "train_test_split.txt").read_text().splitlines()
            )
        }
        class_names = [
            line.split(" ", 1)[1].split(".", 1)[1].replace("_", " ")
            for line in (base / "classes.txt").read_text().splitlines()
        ]
        train_items: list[np.ndarray | str] = []
        train_labels: list[int] = []
        test_items: list[np.ndarray | str] = []
        test_labels: list[int] = []
        for img_id, rel in zip(ids, rel_paths):
            (train_items if is_train[img_id] else test_items).append(str(img_dir / rel))
            (train_labels if is_train[img_id] else test_labels).append(cub_labels[img_id])
        return dict(
            train_items=train_items,
            train_labels=np.array(train_labels),
            test_items=test_items,
            test_labels=np.array(test_labels),
            class_names=class_names,
        )

    raise ValueError(f"Unknown dataset: {name}")
