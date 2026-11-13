#!/usr/bin/env python3
"""Analyze the prespecified no-validation-selection replications.

The pipeline reads only the five registered condition cells and their paired
seed records, computes the paired outcome statistics, and optionally renders
the result table. These runs measure the effect of validation-based checkpoint
selection; they do not replace the primary analysis.

Notes:
    Saved results remain read-only inputs. All summary arrays are built from
    sorted shared seeds so paired differences preserve run alignment.
"""

import argparse
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TypeAlias, TypedDict, cast

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_stats import DATASET_LABELS, paired_stats  # noqa: E402
from ssl_lib.types import BackboneName, DatasetName  # noqa: E402

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_ROOT: Path = PROJECT_ROOT / "results"
EXPECTED_CELLS: set[tuple[DatasetName, BackboneName, int]] = {
    ("cifar10", "dinov2_vitb14", 4),
    ("cifar10", "dinov2_vitb14", 400),
    ("cifar100", "dinov2_vitb14", 4),
    ("cifar100", "dinov2_vitb14", 25),
    ("eurosat", "dinov2_vitb14", 4),
}
EXPECTED_SEEDS: set[int] = {42, 123, 456, 789, 1011}
CellKey: TypeAlias = tuple[DatasetName, BackboneName, int]
NoValCells: TypeAlias = dict[CellKey, dict[str, dict[int, float]]]


class NoValRow(TypedDict):
    """Store paired no-validation estimates for one registered condition.

    Notes:
        Accuracy fields are percentages; ``diff`` and both confidence bounds
        are paired differences in percentage points.
    """

    dataset: DatasetName
    labels_per_class: int
    n_seeds: int
    full_mean: float
    full_std: float
    supervised_mean: float
    supervised_std: float
    diff: float
    ci95: list[float]
    p_paired: float
    p_tost: float


def collect_runs(results_root: Path = RESULTS_ROOT) -> NoValCells:
    """Read and validate no-validation results into paired seed maps.

    Args:
        results_root: Directory containing the saved experiment records.

    Returns:
        Cell/config/seed mapping containing finite accuracy percentages.

    Raises:
        ValueError: If result JSON, identity fields, path, or accuracy is invalid.
        OSError: If a selected no-validation file cannot be read.

    Notes:
        Only the two registered ``*_noval`` tags are collected. JSON data is
        validated before it becomes a cell key or numerical observation.
    """
    cells: defaultdict[CellKey, defaultdict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for path in sorted(Path(results_root).glob("*/*/n*/*_noval_s*.json")):
        try:
            raw_record: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid no-validation run record {path}: {exc}") from exc
        if not isinstance(raw_record, dict) or not all(isinstance(key, str) for key in raw_record):
            raise ValueError(f"Invalid no-validation run record {path}: expected JSON object")
        record = cast(dict[str, object], raw_record)
        tag = record.get("tag")
        if tag not in {"full_noval", "supervised_only_noval"}:
            continue
        dataset = record.get("dataset")
        backbone = record.get("backbone")
        budget = record.get("labels_per_class")
        seed_value = record.get("seed")
        accuracy_value = record.get("test_acc")
        if (
            dataset not in {"cifar10", "cifar100", "eurosat", "cub200"}
            or backbone not in {"dinov2_vitb14", "dino_vitb16", "clip_vitb16"}
            or isinstance(budget, bool)
            or not isinstance(budget, int)
            or isinstance(seed_value, bool)
            or not isinstance(seed_value, int)
            or isinstance(accuracy_value, bool)
            or not isinstance(accuracy_value, (int, float))
        ):
            raise ValueError(f"Invalid no-validation run metadata in {path}")
        key: CellKey = (dataset, backbone, budget)
        seed = seed_value
        accuracy = float(accuracy_value)
        if seed < 0 or not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
            raise ValueError(f"Invalid seed or accuracy in {path}")
        expected_path = Path(results_root) / key[0] / key[1] / f"n{key[2]}" / f"{tag}_s{seed}.json"
        if path.resolve() != expected_path.resolve():
            raise ValueError(f"Run metadata does not match path: {path}")
        if seed in cells[key][tag]:
            raise ValueError(f"Duplicate no-validation result for {key}/{tag}/seed={seed}")
        cells[key][tag][seed] = accuracy
    return {
        key: {tag: dict(seed_map) for tag, seed_map in configs.items()}
        for key, configs in cells.items()
    }


def summarize(cells: NoValCells) -> list[NoValRow]:
    """Calculate paired no-validation estimates for the expected cell matrix.

    Args:
        cells: Validated cell/config/seed mapping returned by ``collect_runs``.

    Returns:
        One summary record per registered cell with paired estimates.

    Raises:
        ValueError: If the expected condition matrix or seed pairs are incomplete.

    Notes:
        Full and supervised arrays use identical sorted seed order. The t-test,
        confidence interval, and TOST all use their within-seed differences.
    """
    actual = set(cells)
    if actual != EXPECTED_CELLS:
        raise ValueError(
            f"No-validation condition set differs: missing={sorted(EXPECTED_CELLS - actual)}, "
            f"unexpected={sorted(actual - EXPECTED_CELLS)}"
        )
    rows: list[NoValRow] = []
    for key in sorted(EXPECTED_CELLS):
        configs = cells[key]
        full = configs.get("full_noval", {})
        supervised = configs.get("supervised_only_noval", {})
        if set(full) != EXPECTED_SEEDS or set(supervised) != EXPECTED_SEEDS:
            raise ValueError(
                f"Expected paired no-validation seeds {sorted(EXPECTED_SEEDS)} in {key}"
            )
        full_values = np.asarray([full[s] for s in sorted(EXPECTED_SEEDS)], dtype=np.float64)
        sup_values = np.asarray([supervised[s] for s in sorted(EXPECTED_SEEDS)], dtype=np.float64)
        mean, ci, p_paired, p_tost = paired_stats(full_values - sup_values, 0.5)
        dataset, _backbone, budget = key
        rows.append(
            {
                "dataset": dataset,
                "labels_per_class": budget,
                "n_seeds": len(EXPECTED_SEEDS),
                "full_mean": float(full_values.mean()),
                "full_std": float(full_values.std(ddof=1)),
                "supervised_mean": float(sup_values.mean()),
                "supervised_std": float(sup_values.std(ddof=1)),
                "diff": mean,
                "ci95": [float(ci[0]), float(ci[1])],
                "p_paired": p_paired,
                "p_tost": p_tost,
            }
        )
    return rows


def render_table(rows: list[NoValRow]) -> str:
    """Render summary records as the manuscript's LaTeX table rows.

    Args:
        rows: Validated estimates produced by ``summarize``.

    Returns:
        Newline-terminated LaTeX row string.

    Notes:
        Formatting rounds values only for presentation; the JSON analysis output
        retains full floating-point precision.
    """
    lines: list[str] = []
    for row in rows:
        lines.append(
            f"{DATASET_LABELS[row['dataset']]} & {row['labels_per_class']} & "
            f"{row['full_mean']:.2f}$\\pm${row['full_std']:.2f} & "
            f"{row['supervised_mean']:.2f}$\\pm${row['supervised_std']:.2f} & "
            f"{row['diff']:+.2f} [{row['ci95'][0]:+.2f}, {row['ci95'][1]:+.2f}] & "
            f"{row['p_paired']:.3f} \\\\"
        )
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    """Write one derived text artifact using an atomic same-directory rename.

    Args:
        path: Destination path for the summary table.
        text: Fully rendered file contents.

    Returns:
        ``None`` after the destination has been replaced with complete bytes.

    Raises:
        OSError: If writing, flushing, or replacing the destination fails.

    Notes:
        The destination directory is created first. Failed writes remove their
        temporary file while leaving an existing destination intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv: list[str] | None = None) -> int:
    """Validate the no-validation matrix and print or write its table.

    Args:
        argv: Optional command-line values used by tests.

    Returns:
        Zero after all expected cells are calculated and rendered.

    Raises:
        SystemExit: Through argparse when data is invalid or incomplete.

    Notes:
        Omitting ``--output-dir`` is read-only. A supplied output path receives
        only ``noval_table.tex``; committed experiment JSON is never changed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_ROOT,
        help="directory containing result JSON inputs (default: repository results/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="optional destination; omitted means read-only",
    )
    args = parser.parse_args(argv)
    try:
        rows = summarize(collect_runs(args.results_root))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(
            f"{row['dataset']:9s} n={row['labels_per_class']:<4d} k={row['n_seeds']} "
            f"SSL {row['full_mean']:6.2f}±{row['full_std']:5.2f}  "
            f"sup {row['supervised_mean']:6.2f}±{row['supervised_std']:5.2f}  "
            f"Δ {row['diff']:+6.2f} [{row['ci95'][0]:+.2f},{row['ci95'][1]:+.2f}]  "
            f"p={row['p_paired']:.3f}"
        )
    table = render_table(rows)
    if args.output_dir is None:
        print(f"\nValidated {len(rows)} no-validation cells (read-only; no files written).")
    else:
        _atomic_write(args.output_dir / "noval_table.tex", table)
        print(f"\nWrote {len(rows)} rows to {args.output_dir / 'noval_table.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
