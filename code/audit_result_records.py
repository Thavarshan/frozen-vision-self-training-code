"""Audit generated run records without referring to manuscript materials.

The command validates artifact provenance and the paired-analysis matrix from
an explicitly selected result tree. It remains independent of manuscript
files and historical outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TypedDict

from ci_collect import _load_artifact
from compute_stats import collect_runs, validate_primary_matrix


class AuditSummary(TypedDict):
    """Describe the validated result set and registered matrix coverage.

    Notes:
        Counts distinguish artifact files from paired analysis cells. Missing
        design entries remain explicit when exploratory incomplete mode is used.
    """

    results_root: str
    artifact_count: int
    paired_cell_count: int
    problems: list[str]
    exploratory: bool


def audit_result_tree(results_root: Path, allow_incomplete: bool = False) -> AuditSummary:
    """Validate artifact identity and paired design under one results root.

    Args:
        results_root: Directory containing dataset/backbone/budget JSON records.
        allow_incomplete: Preserve missing matrix diagnostics rather than
            raising when the registered primary design is not fully present.

    Returns:
        A JSON-compatible summary of validated files, cells, and design issues.

    Raises:
        FileNotFoundError: If the selected results directory does not exist.
        ValueError: If any artifact is malformed, has invalid provenance, or
            its path disagrees with its embedded identity.

    Notes:
        The audit only reads the selected tree. It does not rewrite result
        records, generate manuscript tables, or claim historical provenance.
    """
    root = Path(results_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"results directory does not exist: {root}")
    records = sorted(root.glob("*/*/n*/*_s*.json"))
    for record_path in records:
        record = _load_artifact(record_path, root)
        dataset = record["dataset"]
        backbone = record["backbone"]
        budget = record["labels_per_class"]
        expected = root / dataset / backbone / f"n{budget}" / record_path.name
        if record_path.resolve() != expected.resolve():
            raise ValueError(f"result path and embedded identity disagree: {record_path}")

    cells = collect_runs(root)
    problems = validate_primary_matrix(cells, allow_incomplete=allow_incomplete)
    return {
        "results_root": str(root),
        "artifact_count": len(records),
        "paired_cell_count": len(cells),
        "problems": problems,
        "exploratory": bool(problems),
    }


def main() -> int:
    """Parse audit options, print the summary, and return a process status.

    Returns:
        Zero when the requested complete or exploratory audit succeeds.

    Raises:
        SystemExit: Through argparse when the input path or records are invalid.
        OSError: If a result file cannot be read.

    Notes:
        The caller must explicitly opt into partial matrix validation. A
        malformed artifact remains an error in either mode.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="report missing paired cells as exploratory diagnostics",
    )
    args = parser.parse_args()
    try:
        summary = audit_result_tree(args.results_root, allow_incomplete=args.allow_incomplete)
    except (FileNotFoundError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
