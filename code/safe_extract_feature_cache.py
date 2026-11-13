#!/usr/bin/env python3
"""Safely extract and validate one allowlisted feature-cache archive.

Archive member types, names, counts, and sizes are checked before extraction.
Accepted members are staged away from the target, validated against the cache
schema, and moved into place only after the full archive is available.

Notes:
    Archive contents are untrusted input. The allowlist intentionally includes
    only the two feature arrays and metadata file for one registered dataset and
    backbone; symlinks, traversal paths, and unrelated members are rejected.
"""

import argparse
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssl_lib.backbones import BACKBONES  # noqa: E402
from ssl_lib.extract import DATASETS, FEATURES_ROOT, validate_cache  # noqa: E402
from ssl_lib.types import BackboneName, DatasetName  # noqa: E402

MAX_ARCHIVE_BYTES: int = 5 * 1024**3
MAX_MEMBERS: int = 16


def safe_extract(archive: Path, dataset: DatasetName, backbone: BackboneName) -> Path:
    """Extract one approved cache archive and validate its final directory.

    Args:
        archive: Gzipped TAR file containing one cache tree.
        dataset: Registered dataset identifier requested by the caller.
        backbone: Registered encoder identifier requested by the caller.

    Returns:
        Validated canonical cache directory beneath ``data/features``.

    Raises:
        ValueError: If the archive violates the member, path, size, or cache schema.
        OSError: If archive files cannot be read or staged.
        RuntimeError: If the runtime lacks the required TAR data filter.

    Notes:
        Extraction occurs in a temporary directory beside the target. Existing
        valid caches are returned without replacement; invalid staged caches
        are removed before the error propagates.
    """
    if dataset not in DATASETS or backbone not in BACKBONES:
        raise ValueError("unknown dataset or backbone")
    if archive.is_symlink() or not archive.is_file():
        raise ValueError(f"archive is not a regular file: {archive}")
    if archive.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"archive exceeds the {MAX_ARCHIVE_BYTES}-byte safety limit")
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("safe archive extraction requires Python 3.10.12 or newer")

    target = FEATURES_ROOT / dataset / backbone
    if target.exists():
        validate_cache(dataset, backbone, allow_legacy=True)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"data/features/{dataset}/{backbone}/"
    allowed_files = {prefix + name for name in ("train.npz", "test.npz", "meta.json")}
    allowed_dirs = {
        "data",
        "data/features",
        f"data/features/{dataset}",
        f"data/features/{dataset}/{backbone}",
    }
    seen: set[str] = set()
    members: list[tarfile.TarInfo] = []
    total_size = 0
    with tarfile.open(archive, mode="r:gz") as bundle:
        archive_members = bundle.getmembers()
        if len(archive_members) > MAX_MEMBERS:
            raise ValueError(f"archive contains more than {MAX_MEMBERS} members")
        for member in archive_members:
            name = member.name.rstrip("/")
            if name in seen:
                raise ValueError(f"duplicate archive path: {name}")
            seen.add(name)
            posix = PurePosixPath(member.name)
            if posix.is_absolute() or ".." in posix.parts or "\\" in member.name:
                raise ValueError(f"unsafe archive path: {member.name}")
            if member.isdir() and name in allowed_dirs:
                pass
            elif member.isfile() and member.name in allowed_files:
                if member.size < 0:
                    raise ValueError(f"invalid size for archive member: {member.name}")
                total_size += member.size
                if total_size > MAX_ARCHIVE_BYTES:
                    raise ValueError("expanded cache exceeds the safety size limit")
            else:
                raise ValueError(f"archive contains a non-allowlisted member: {member.name}")
            # Apply Python's data filter before extraction, in addition to the
            # explicit path/type allowlist above.
            tarfile.data_filter(member, str(target.parent))
            members.append(member)
    if seen & allowed_files != allowed_files:
        raise ValueError(f"archive is missing required files: {sorted(allowed_files - seen)}")

    stage = Path(tempfile.mkdtemp(prefix=".feature-cache-", dir=target.parent))
    try:
        with tarfile.open(archive, mode="r:gz") as bundle:
            bundle.extractall(stage, members=members, filter="data")
        staged_target = stage / "data" / "features" / dataset / backbone
        if not staged_target.is_dir():
            raise ValueError("archive did not produce the expected feature-cache directory")
        os.replace(staged_target, target)
        try:
            validate_cache(dataset, backbone, allow_legacy=True)
        except Exception:
            shutil.rmtree(target)
            raise
        return target
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """Validate CLI identifiers and extract the requested cache archive.

    Args:
        argv: Optional arguments supplied by callers or tests.

    Returns:
        Zero after the canonical cache directory has passed validation.

    Raises:
        SystemExit: Through argparse if arguments or archive validation fail.

    Notes:
        Dataset and encoder choices are checked by argparse and again by the
        extraction function before paths are constructed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), required=True)
    args = parser.parse_args(argv)
    try:
        target = safe_extract(args.archive, args.dataset, args.backbone)
    except (OSError, RuntimeError, tarfile.TarError, ValueError) as exc:
        parser.error(str(exc))
    print(f"validated feature cache at {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
