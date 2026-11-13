"""Validate that maintained training guides and their local links are present.

The check deliberately covers only the public training-guide directory. It
does not inspect or require private manuscripts, historical result records,
research reports, or caches.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

LINK_PATTERN: re.Pattern[str] = re.compile(r"\[[^\]]+\]\(([^)\s]+)(?:\s+[^)]*)?\)")
REQUIRED_GUIDES: tuple[str, ...] = (
    "installation-and-compute.md",
    "datasets-and-partitions.md",
    "feature-extraction.md",
    "training-and-evaluation.md",
    "analysis-and-provenance.md",
    "troubleshooting.md",
)
EXPECTED_AUTHOR_BLOCK: str = (
    "authors:\n"
    "  - family-names: Thayananthajothy\n"
    "    given-names: Bamini\n"
    "  - given-names: Amirthalingam\n"
    "    family-names: Ramanan"
)
GENERATED_DIRECTORY_NAMES: frozenset[str] = frozenset(
    {".git", ".venv", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__"}
)


def local_link_targets(document: Path, text: str) -> list[Path]:
    """Return local Markdown link targets resolved from one document.

    Args:
        document: Markdown file containing link destinations.
        text: Full document contents to scan.

    Returns:
        Resolved local filesystem targets; external URLs and same-page anchors
        are omitted.

    Notes:
        Query strings and fragments are stripped before path existence checks.
        The validator intentionally avoids network access during CI.
    """
    targets: list[Path] = []
    for match in LINK_PATTERN.finditer(text):
        destination = match.group(1)
        if destination.startswith(("https://", "http://", "mailto:", "#")):
            continue
        local_path = destination.split("#", 1)[0].split("?", 1)[0]
        if local_path:
            targets.append((document.parent / local_path).resolve())
    return targets


def validate_training_docs(root: Path) -> list[str]:
    """Check required guide files and ensure every local link resolves.

    Args:
        root: Repository root containing `docs/training`.

    Returns:
        Human-readable errors; an empty list means the guide set is complete.

    Notes:
        Files are opened as UTF-8. Relative links are resolved against their
        source guide, so moving a guide requires updating its references.
    """
    guide_root = root / "docs" / "training"
    errors: list[str] = []
    for name in REQUIRED_GUIDES:
        path = guide_root / name
        if not path.is_file():
            errors.append(f"missing required training guide: {path.relative_to(root)}")
    for document in sorted(guide_root.glob("*.md")):
        text = document.read_text(encoding="utf-8")
        for target in local_link_targets(document, text):
            if not target.exists():
                errors.append(
                    f"broken local link in {document.relative_to(root)}: {target} does not exist"
                )
    citation = (root / "CITATION.cff").read_text(encoding="utf-8")
    if EXPECTED_AUTHOR_BLOCK not in citation:
        errors.append(
            "CITATION.cff author order or structured names do not match the project record"
        )
    if 'license: "Apache-2.0"' not in citation:
        errors.append("CITATION.cff must identify the Apache-2.0 license")
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    if "Version 2.0, January 2004" not in license_text:
        errors.append("LICENSE is missing the Apache License 2.0 text")
    workflow_root = root / ".github" / "workflows"
    workflow_names = sorted(path.name for path in workflow_root.glob("*.yml"))
    if workflow_names != ["python-ci.yml"]:
        errors.append(f"expected only python-ci.yml in workflows; found {workflow_names}")
    forbidden_suffixes = {".ipynb", ".pdf", ".docx", ".pth", ".pt", ".ckpt", ".npz"}
    for path in root.rglob("*"):
        relative_parts = path.relative_to(root).parts
        if any(part in GENERATED_DIRECTORY_NAMES for part in relative_parts):
            continue
        if path.is_file() and path.suffix.lower() in forbidden_suffixes:
            errors.append(f"source export contains generated or historical artifact: {path}")
    return errors


def main() -> int:
    """Run the training-guide check from the repository checkout.

    Returns:
        Exit status zero for complete guides or one when any check fails.

    Raises:
        OSError: If a guide cannot be read due to a filesystem failure.

    Notes:
        The root is derived from this file's location, so the command is
        independent of the caller's current directory.
    """
    repository_root = Path(__file__).resolve().parents[1]
    errors = validate_training_docs(repository_root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Training documentation paths and local links are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
