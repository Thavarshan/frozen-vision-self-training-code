"""Create, validate, and persist integrity metadata for experiment artifacts.

Canonical hashes bind JSON-compatible provenance to result records. Atomic
writers and resume checks use these helpers to keep experiment artifacts
complete and to reject inputs whose contents changed after creation.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path

from .types import WorkflowContext

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
GIT_REVISION_PATTERN: re.Pattern[str] = re.compile(r"^[0-9a-f]{40}$")


def workflow_context_identity(
    parent_revision: str, implementation_revision: str
) -> WorkflowContext:
    """Validate and pair the revisions that identify one workflow operation.

    Args:
        parent_revision: Full lowercase Git SHA of the research repository.
        implementation_revision: Full lowercase Git SHA of the code checkout.

    Returns:
        A typed context mapping suitable for JSON provenance records.

    Raises:
        ValueError: If either value is not a full lowercase 40-character SHA.

    Notes:
        Both values are supplied by checkout or orchestration boundaries. A
        short SHA or branch name cannot prove that a run used the pinned code.
    """
    if not GIT_REVISION_PATTERN.fullmatch(parent_revision):
        raise ValueError("parent revision must be a lowercase 40-character Git commit SHA")
    if not GIT_REVISION_PATTERN.fullmatch(implementation_revision):
        raise ValueError("implementation revision must be a lowercase 40-character Git commit SHA")
    return {
        "parent_repository_revision": parent_revision,
        "implementation_repository_revision": implementation_revision,
    }


def digest_file(path: Path) -> str:
    """Calculate a streaming SHA-256 digest for a file.

    Args:
        path: File whose exact bytes define the digest.

    Returns:
        Lowercase hexadecimal SHA-256 digest.

    Raises:
        OSError: If the path cannot be opened or read.

    Notes:
        One-megabyte blocks bound memory use for multi-gigabyte feature caches.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    """Hash a JSON value using deterministic key and separator ordering.

    Args:
        value: JSON-compatible value whose serialization is to be fingerprinted.

    Returns:
        Lowercase hexadecimal SHA-256 digest of the canonical representation.

    Raises:
        TypeError: If the value cannot be serialized as JSON.
        ValueError: If a non-finite float appears in the value.

    Notes:
        The hash is content based, so dictionary insertion order does not affect it.
    """
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    """Write JSON through a flushed same-directory temporary file.

    Args:
        path: Destination JSON path.
        value: JSON-compatible record to serialize.

    Returns:
        ``None`` after the destination has been atomically replaced.

    Raises:
        OSError: If the directory, temporary file, or replacement is unavailable.
        TypeError: If ``value`` cannot be serialized as JSON.

    Notes:
        Same-directory replacement makes result metadata atomic to readers and
        prevents a failed write from leaving a truncated evidence record.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def source_identity() -> dict[str, object]:
    """Describe the active experiment implementation and source fingerprint.

    Returns:
        Git revision, dirty-state flag, and SHA-256 hashes of active source inputs.

    Notes:
        The tracked inputs include runner/library code, dependency manifests,
        and model provenance; documentation-only edits do not change training
        identity.
    """
    sources = [PROJECT_ROOT / "code" / "run_experiment.py"]
    sources.extend(sorted((PROJECT_ROOT / "code" / "ssl_lib").glob("*.py")))
    for path in (
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "code" / "model_provenance.json",
    ):
        if path.is_file():
            sources.append(path)
    revision = None
    dirty = None
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--",
                    "code/run_experiment.py",
                    "code/ssl_lib",
                    "requirements.txt",
                    "pyproject.toml",
                    "code/model_provenance.json",
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "git_revision": revision,
        "working_tree_dirty": dirty,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): digest_file(path)
            for path in sources
            if path.is_file()
        },
    }


def _package_version(distribution: str) -> str | None:
    """Read an installed distribution version without importing its package.

    Args:
        distribution: Installed package metadata name.

    Returns:
        Version string, or ``None`` when that optional package is absent.

    Notes:
        Metadata lookup keeps provenance collection independent of optional
        modules such as ``open_clip_torch`` that may not be installed.
    """
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_identity(
    torch_version: object, numpy_version: object, device: object
) -> dict[str, object]:
    """Collect the runtime fields needed to interpret a training result.

    Args:
        torch_version: Loaded PyTorch version value.
        numpy_version: Loaded NumPy version value.
        device: Selected training device.

    Returns:
        Platform, Python, core-library, optional-library, and device metadata.

    Notes:
        The values identify the environment; they do not claim bitwise
        reproducibility across CPU, CUDA, or Metal backends.
    """
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": str(torch_version),
        "torchvision": _package_version("torchvision"),
        "numpy": str(numpy_version),
        "scipy": _package_version("scipy"),
        "scikit_learn": _package_version("scikit-learn"),
        "open_clip_torch": _package_version("open_clip_torch"),
        "device": str(device),
    }


def check_resume(path: Path, manifest: dict[str, object]) -> bool:
    """Check whether an existing run exactly matches current provenance.

    Args:
        path: Existing result JSON path, if any.
        manifest: Expected full run identity and execution inputs.

    Returns:
        ``False`` when no result exists; ``True`` for an exact modern match.

    Raises:
        ValueError: When saved JSON is malformed, historical, corrupt, or differs.

    Notes:
        Historical records stay intact because their missing execution
        provenance cannot establish that they are safe to overwrite.
    """
    path = Path(path)
    if not path.exists():
        return False
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid existing result {path}: {exc}") from exc
    provenance = result.get("provenance") if isinstance(result, dict) else None
    if not isinstance(provenance, dict) or not isinstance(provenance.get("manifest"), dict):
        raise ValueError(
            f"Historical result {path} has no verifiable provenance; retain it and use a new --tag"
        )
    recorded_hash = provenance.get("sha256")
    if recorded_hash != canonical_hash(provenance["manifest"]):
        raise ValueError(f"Existing result {path} has a corrupt provenance fingerprint")
    if recorded_hash != canonical_hash(manifest):
        raise ValueError(f"Existing result {path} has different provenance; use a new --tag")
    return True
