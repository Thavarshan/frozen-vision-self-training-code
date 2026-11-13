"""Test cache metadata, integrity validation, and safe archive extraction.

The suite constructs tiny in-memory arrays and synthetic NPZ/TAR archives. It
never downloads a dataset or pretrained model, and all filesystem mutations are
confined to pytest-owned temporary directories.
"""

import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import safe_extract_feature_cache
from ssl_lib import extract
from ssl_lib.backbones import BACKBONES, TRANSFORM_DESC
from ssl_lib.types import BackboneName, FloatArray, IntArray, ModelProvenance


def _model_provenance(backbone: BackboneName) -> ModelProvenance:
    """Create synthetic model identity accepted by cache writer tests.

    Args:
        backbone: Registered encoder whose committed descriptor is embedded.

    Returns:
        Provenance mapping with a deterministic synthetic state fingerprint.

    Notes:
        No model is loaded. The state hash is a fixed test value and is used only
        to exercise cache schema and validation behavior.
    """
    return {
        "manifest": extract._model_manifest(backbone),
        "model_state_sha256": "a" * 64,
        "state_hash_scope": "synthetic test state",
        "libraries": {"torch": "test", "torchvision": None},
    }


def _write_synthetic_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, FloatArray, IntArray]:
    """Write two synthetic feature splits under an isolated cache root.

    Args:
        tmp_path: Pytest-owned path used as the cache root parent.
        monkeypatch: Fixture replacing the repository cache location.

    Returns:
        Cache directory, expected train features, and expected labels.

    Notes:
        Two samples and a small registered class set keep the fixture fast while
        the actual registered feature dimension exercises metadata checks.
    """
    monkeypatch.setattr(extract, "FEATURES_ROOT", tmp_path / "features")
    backbone: BackboneName = "dinov2_vitb14"
    dim = BACKBONES[backbone]["dim"]
    features = np.arange(2 * dim, dtype=np.float32).reshape(2, dim)
    labels = np.array([0, 1], dtype=np.int64)
    path = extract.write_cache(
        "cifar10",
        backbone,
        features,
        labels,
        features + 1,
        labels,
        ["class0", "class1"],
        model_provenance=_model_provenance(backbone),
        extraction_device=torch.device("cpu"),
    )
    return path, features, labels


def test_cache_roundtrip_records_fingerprints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round-trip arrays and verify the generated cache identity metadata.

    Args:
        tmp_path: Temporary parent for the synthetic feature cache.
        monkeypatch: Fixture redirecting cache reads and writes.

    Returns:
        ``None`` after matching arrays and checking provenance hashes.

    Notes:
        The feature matrices and model provenance are synthetic; no external
        data or model loader is invoked.
    """
    path, expected_features, expected_labels = _write_synthetic_cache(tmp_path, monkeypatch)

    data = extract.load_features("cifar10", "dinov2_vitb14")

    np.testing.assert_array_equal(data["X_train"], expected_features)
    np.testing.assert_array_equal(data["y_train"], expected_labels)
    assert data["cache_provenance"]["legacy"] is False
    assert len(data["cache_provenance"]["fingerprint"]) == 64
    model_metadata = data["cache_provenance"]["meta"].get("model")
    assert isinstance(model_metadata, dict)
    assert model_metadata.get("model_state_sha256") == "a" * 64


def test_cache_checksum_detects_changed_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect raw NPZ changes even when the changed archive still exists.

    Args:
        tmp_path: Temporary location for the synthetic cache files.
        monkeypatch: Fixture redirecting cache storage.

    Returns:
        ``None`` after altered bytes fail the committed SHA-256 check.

    Notes:
        Appending one byte is enough to trigger content-integrity validation.
    """
    path, _, _ = _write_synthetic_cache(tmp_path, monkeypatch)
    train = path / "train.npz"
    train.write_bytes(train.read_bytes() + b"corruption")

    with pytest.raises(ValueError, match="checksum mismatch"):
        extract.validate_cache("cifar10", "dinov2_vitb14")


def test_legacy_cache_requires_explicit_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Require explicit permission before using checksum-free legacy caches.

    Args:
        tmp_path: Temporary parent for a hand-built legacy cache.
        monkeypatch: Fixture replacing the production cache root.

    Returns:
        ``None`` after checking strict rejection and warning-backed opt-in.

    Notes:
        The legacy fixture contains valid arrays but no provenance or hashes,
        proving structural validity is not treated as content authenticity.
    """
    monkeypatch.setattr(extract, "FEATURES_ROOT", tmp_path / "features")
    path = extract.cache_dir("cifar10", "dinov2_vitb14")
    path.mkdir(parents=True)
    features = np.zeros((2, 768), dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    np.savez_compressed(path / "train.npz", features=features, labels=labels)
    np.savez_compressed(path / "test.npz", features=features, labels=labels)
    (path / "meta.json").write_text(
        json.dumps(
            {
                "dataset": "cifar10",
                "backbone": "dinov2_vitb14",
                "feature_dim": 768,
                "transform": TRANSFORM_DESC,
                "n_train": 2,
                "n_test": 2,
                "num_classes": 2,
                "class_names": ["class0", "class1"],
            }
        )
    )

    with pytest.raises(ValueError, match="allow-legacy-cache"):
        extract.validate_cache("cifar10", "dinov2_vitb14")
    with pytest.warns(RuntimeWarning, match="no content checksums"):
        result = extract.validate_cache("cifar10", "dinov2_vitb14", allow_legacy=True)
    assert result["legacy"] is True


def _make_cache_archive(path: Path, *, include_unsafe: bool = False) -> None:
    """Build a gzipped cache archive with optional traversal member.

    Args:
        path: Archive path to create under a temporary test directory.
        include_unsafe: Add one member whose name attempts directory traversal.

    Returns:
        ``None`` after writing deterministic synthetic NPZ and JSON payloads.

    Notes:
        Archive contents are generated in memory from tiny arrays. The unsafe
        member tests path validation before any extraction can escape the root.
    """
    prefix = "data/features/cifar10/dinov2_vitb14/"
    features = np.zeros((2, 768), dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    payloads: dict[str, bytes] = {}
    for name in ("train.npz", "test.npz"):
        stream = io.BytesIO()
        np.savez_compressed(stream, features=features, labels=labels)
        payloads[prefix + name] = stream.getvalue()
    payloads[prefix + "meta.json"] = json.dumps(
        {
            "dataset": "cifar10",
            "backbone": "dinov2_vitb14",
            "feature_dim": 768,
            "transform": TRANSFORM_DESC,
            "n_train": 2,
            "n_test": 2,
            "num_classes": 2,
            "class_names": ["class0", "class1"],
        }
    ).encode()
    with tarfile.open(path, "w:gz") as archive:
        for directory in (
            "data",
            "data/features",
            "data/features/cifar10",
            "data/features/cifar10/dinov2_vitb14",
        ):
            item = tarfile.TarInfo(directory + "/")
            item.type = tarfile.DIRTYPE
            archive.addfile(item)
        for name, data in payloads.items():
            item = tarfile.TarInfo(name)
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))
        if include_unsafe:
            item = tarfile.TarInfo("../../outside.txt")
            item.size = 1
            archive.addfile(item, io.BytesIO(b"x"))


def test_safe_archive_extraction_validates_cache_before_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate archive paths, extract files, then verify the resulting cache.

    Args:
        tmp_path: Isolated temporary root for archive and extracted content.
        monkeypatch: Fixture redirecting both cache-root references.

    Returns:
        ``None`` after checking the allow-listed extracted file set.

    Notes:
        The archive contains only synthetic legacy arrays, so successful
        structural validation warns that original checksums are unavailable.
    """
    archive = tmp_path / "cache.tar.gz"
    _make_cache_archive(archive)
    monkeypatch.setattr(extract, "FEATURES_ROOT", tmp_path / "features")
    monkeypatch.setattr(safe_extract_feature_cache, "FEATURES_ROOT", tmp_path / "features")

    with pytest.warns(RuntimeWarning, match="no content checksums"):
        target = safe_extract_feature_cache.safe_extract(archive, "cifar10", "dinov2_vitb14")
    assert target.is_dir()
    assert sorted(path.name for path in target.iterdir()) == ["meta.json", "test.npz", "train.npz"]


def test_safe_archive_extraction_rejects_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unsafe TAR member names and prevent writes outside extraction root.

    Args:
        tmp_path: Pytest-owned source and destination root.
        monkeypatch: Fixture redirecting the production cache directories.

    Returns:
        ``None`` after asserting the archive parser rejects traversal attempts.

    Notes:
        The unsafe member points to a sibling path; its absence verifies no
        partial extraction escaped the temporary root.
    """
    archive = tmp_path / "unsafe.tar.gz"
    _make_cache_archive(archive, include_unsafe=True)
    monkeypatch.setattr(extract, "FEATURES_ROOT", tmp_path / "features")
    monkeypatch.setattr(safe_extract_feature_cache, "FEATURES_ROOT", tmp_path / "features")

    with pytest.raises(ValueError, match="non-allowlisted member|unsafe archive path"):
        safe_extract_feature_cache.safe_extract(archive, "cifar10", "dinov2_vitb14")
    assert not (tmp_path / "outside.txt").exists()
