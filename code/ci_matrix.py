#!/usr/bin/env python3
"""Emit a GitHub Actions matrix (JSON) of runs that are MISSING from results/.

Used by .github/workflows/train-grid.yml: the setup job runs this and fans
out one job per entry.  Seeds are chunked so no job exceeds the runner
budget (slow cells get fewer seeds per job).

Usage:
  python code/ci_matrix.py --tier tier1
  python code/ci_matrix.py --cells "cifar100:dinov2_vitb14:100:full:42,123,456"
  python code/ci_matrix.py --tier tier2 --seeds-per-job-override 1
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssl_lib.configs import BUDGETS, Cell, get_ablation_configs, tier_cells  # noqa: E402
from ssl_lib.types import BackboneName, ConfigName, DatasetName  # noqa: E402

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_ROOT: Path = PROJECT_ROOT / "results"

# CPU-runner minutes per run (rough); used to chunk seeds per job (<300 min)
TIME_HINT_MIN: dict[tuple[DatasetName, int], int] = {
    ("cifar100", 100): 90,
    ("cifar10", 400): 60,
    ("cifar100", 25): 25,
    ("cifar100", 4): 15,
    ("cifar10", 100): 15,
    ("cifar10", 25): 15,
    ("cifar10", 4): 15,
    ("eurosat", 4): 15,
    ("eurosat", 25): 15,
    ("eurosat", 100): 15,
    ("cub200", 5): 15,
    ("cub200", 15): 15,
}
JOB_BUDGET_MIN: int = 280
BACKBONES: set[BackboneName] = {"dinov2_vitb14", "dino_vitb16", "clip_vitb16"}
MAX_MATRIX_JOBS: int = 256


class MatrixEntry(TypedDict):
    """Describe one validated task passed to a GitHub Actions matrix job.

    Notes:
        The workflow expression layer receives only JSON-compatible values:
        registered identifiers, an integer budget, and a space-separated seed
        string that the runner parses into integer arguments.
    """

    dataset: DatasetName
    backbone: BackboneName
    budget: int
    config: ConfigName
    seeds: str


class WorkflowMatrix(TypedDict):
    """Represent the complete matrix object accepted by GitHub Actions.

    Notes:
        The ``include`` array is emitted as compact single-line JSON so the
        workflow output-file protocol can safely pass it to ``fromJSON``.
    """

    include: list[MatrixEntry]


def write_github_outputs(matrix: WorkflowMatrix, output_path: Path) -> None:
    """Append validated matrix metadata to a GitHub Actions output file.

    Args:
        matrix: JSON-compatible matrix produced by the local validation logic.
        output_path: Existing workflow-provided ``GITHUB_OUTPUT`` file.

    Returns:
        ``None`` after the serialized matrix and empty-state flag are appended.

    Raises:
        OSError: If the workflow output file cannot be opened or written.

    Notes:
        The GitHub runner creates the output file before invoking this command.
        Matrix values have already passed identifier and seed validation.
    """
    with output_path.open("a", encoding="utf-8") as output_file:
        output_file.write(f"matrix={json.dumps(matrix, separators=(',', ':'))}\n")
        output_file.write(f"empty={str(not matrix['include']).lower()}\n")


def parse_cells(value: str) -> list[Cell]:
    """Parse and validate manually supplied experiment-cell specifications.

    Args:
        value: Semicolon-separated dataset, encoder, budget, config, and seed
            groups. Each group uses ``dataset:backbone:budget:config:seed,...``.

    Returns:
        Validated cells with integer budgets and seed lists.

    Raises:
        ValueError: If any identifier, budget, configuration, or seed is invalid.

    Notes:
        Inputs can reach workflow expressions and filesystem paths. Registry
        checks and numeric grammar checks happen here before any matrix entry
        is serialized or used to construct a result path.
    """
    if not value:
        return []
    parsed: list[Cell] = []
    for spec in value.split(";"):
        parts = spec.split(":")
        if len(parts) != 5:
            raise ValueError("each cell must be dataset:backbone:budget:config:seed,seed")
        raw_dataset, raw_backbone, raw_budget, raw_config, raw_seeds = parts
        if raw_dataset not in BUDGETS:
            raise ValueError(f"unknown dataset: {raw_dataset!r}")
        if raw_backbone not in BACKBONES:
            raise ValueError(f"unknown backbone: {raw_backbone!r}")
        if raw_config not in get_ablation_configs():
            raise ValueError(f"unknown configuration: {raw_config!r}")
        ds: DatasetName = raw_dataset
        bb: BackboneName = raw_backbone
        cfg: ConfigName = raw_config
        if not re.fullmatch(r"[0-9]+", raw_budget):
            raise ValueError("budget must be a positive integer")
        budget = int(raw_budget)
        if budget not in BUDGETS[ds]:
            raise ValueError(f"budget {budget} is not configured for {ds}")
        if cfg not in get_ablation_configs():
            raise ValueError(f"unknown configuration: {cfg!r}")
        seed_parts = raw_seeds.split(",")
        if not seed_parts or any(not re.fullmatch(r"[0-9]+", s) for s in seed_parts):
            raise ValueError("seeds must be comma-separated non-negative integers")
        seeds = [int(s) for s in seed_parts]
        if any(s > 2**32 - 1 for s in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("seeds must be unique integers in the NumPy RandomState range")
        parsed.append((ds, bb, budget, cfg, seeds))
    return parsed


def chunk(seeds: list[int], per_run_min: int, override: int | None = None) -> list[list[int]]:
    """Divide missing seeds into jobs that fit the configured time budget.

    Args:
        seeds: Ordered run seeds that still lack result JSON files.
        per_run_min: Estimated minutes for one dataset/configuration run.
        override: Optional explicit maximum seeds in every job.

    Returns:
        Ordered seed groups sized to stay below the GitHub job time budget.

    Raises:
        ValueError: If the estimated per-run duration is not positive or an
            explicit chunk size is not positive.

    Notes:
        Ceiling behavior is intentionally avoided: the floor division makes
        groups conservative when runtime estimates are approximate.
    """
    if per_run_min < 1 or (override is not None and override < 1):
        raise ValueError("per-run minutes and override must be positive")
    per_job = override or max(1, JOB_BUDGET_MIN // per_run_min)
    return [seeds[i : i + per_job] for i in range(0, len(seeds), per_job)]


def missing(
    dataset: DatasetName,
    backbone: BackboneName,
    pc: int,
    config: ConfigName,
    seeds: list[int],
    results_root: Path = RESULTS_ROOT,
) -> list[int]:
    """Return seeds whose canonical result files do not exist yet.

    Args:
        dataset: Registered dataset identifier.
        backbone: Registered encoder identifier.
        pc: Labels-per-class budget used in the result directory name.
        config: Registered configuration represented in each result filename.
        seeds: Candidate seed list in requested order.
        results_root: Result tree checked to decide which seeds need execution.

    Returns:
        Subsequence of seeds without a corresponding result path.

    Notes:
        This check only decides which jobs to schedule; the runner performs
        provenance validation before it resumes or replaces any existing run.
    """
    return [
        s
        for s in seeds
        if not (results_root / dataset / backbone / f"n{pc}" / f"{config}_s{s}.json").exists()
    ]


def main() -> None:
    """Build and print a validated GitHub Actions matrix as JSON.

    Returns:
        ``None`` after printing one JSON matrix and a workflow notice.

    Raises:
        SystemExit: Through argparse when CLI values or matrix size are invalid.

    Notes:
        Tier presets and manual cells are merged, duplicate runs are rejected,
        and each missing seed group is bounded using the configured run-time
        estimate. No training, data loading, or result writes happen here.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["tier1", "tier2"])
    ap.add_argument(
        "--cells", type=str, default="", help="semicolon-separated ds:bb:pc:cfg:seed,seed,..."
    )
    ap.add_argument("--seeds-per-job-override", type=int, default=None)
    ap.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_ROOT,
        help="result tree used to exclude completed runs",
    )
    ap.add_argument(
        "--github-output",
        type=Path,
        help="append matrix and empty outputs to this GitHub Actions output file",
    )
    args = ap.parse_args()

    if args.seeds_per_job_override is not None and not 1 <= args.seeds_per_job_override <= 18:
        ap.error("--seeds-per-job-override must be between 1 and 18")
    if not args.tier and not args.cells:
        ap.error("provide --tier or --cells")

    wanted: list[Cell] = []
    if args.tier:
        wanted += [(d, b, p, c, list(s)) for d, b, p, c, s in tier_cells(args.tier)]
    try:
        wanted += parse_cells(args.cells)
    except ValueError as exc:
        ap.error(str(exc))

    seen: set[tuple[DatasetName, BackboneName, int, ConfigName, int]] = set()
    for ds, bb, pc, cfg, seeds in wanted:
        for seed in seeds:
            key = (ds, bb, pc, cfg, seed)
            if key in seen:
                ap.error("duplicate run requested: " + ":".join(map(str, key)))
            seen.add(key)

    entries: list[MatrixEntry] = []
    for ds, bb, pc, cfg, seeds in wanted:
        todo = missing(ds, bb, pc, cfg, seeds, args.results_root)
        if not todo:
            continue
        per_run = TIME_HINT_MIN.get((ds, pc), 20)
        for group in chunk(todo, per_run, args.seeds_per_job_override):
            entries.append(
                dict(
                    dataset=ds,
                    backbone=bb,
                    budget=pc,
                    config=cfg,
                    seeds=" ".join(str(s) for s in group),
                )
            )

    if len(entries) > MAX_MATRIX_JOBS:
        ap.error(f"matrix exceeds GitHub Actions limit of {MAX_MATRIX_JOBS} jobs")

    matrix: WorkflowMatrix = {"include": entries}
    print(json.dumps(matrix, separators=(",", ":")))
    if args.github_output is not None:
        try:
            write_github_outputs(matrix, args.github_output)
        except OSError as exc:
            ap.error(f"could not write GitHub Actions outputs: {exc}")
    print(
        f"::notice::{len(entries)} jobs, {sum(len(e['seeds'].split()) for e in entries)} runs",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
