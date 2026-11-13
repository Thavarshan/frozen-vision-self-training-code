#!/usr/bin/env python3
"""Paired statistical analysis of full (SSL) vs supervised_only per cell.

SSL and supervised runs share seeds AND labelled subsets (both are drawn
with the run seed), so the design is paired: statistics are computed on
per-seed differences d_s = SSL_s - Supervised_s.

Per cell with >= 2 shared seeds:
- mean +/- std per config, mean paired difference
- screening-stage and confirmatory paired t-test p-values
- 95% CI on the mean paired difference (t distribution, df = n-1)
- paired TOST equivalence test (delta = 0.5 pp): p = max of two
  one-sided t-tests on the paired differences
- Benjamini-Hochberg q_map across the 24 screening tests and q_confirm
  across the five added-seed confirmatory tests

Outputs results/stats_table.tex (LaTeX rows) and results/stats_summary.json.

Usage: python code/compute_stats.py [--delta 0.5]
"""

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TypeAlias, TypedDict, cast

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from ssl_lib.types import BackboneName, DatasetName

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_ROOT: Path = PROJECT_ROOT / "results"

DATASET_LABELS: dict[DatasetName, str] = {
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
    "eurosat": "EuroSAT",
    "cub200": "CUB-200",
}
BACKBONE_LABELS: dict[BackboneName, str] = {
    "dinov2_vitb14": "DINOv2",
    "dino_vitb16": "DINO v1",
    "clip_vitb16": "CLIP",
}

# The prespecified primary comparison contains 24 dataset/backbone/budget
# conditions. Keeping this design explicit prevents missing cells from silently
# shrinking the Benjamini-Hochberg family.
EXPECTED_PRIMARY_CELLS: set[tuple[DatasetName, BackboneName, int]] = {
    ("cifar10", "clip_vitb16", 4),
    ("cifar10", "clip_vitb16", 400),
    ("cifar10", "dino_vitb16", 4),
    ("cifar10", "dino_vitb16", 400),
    ("cifar10", "dinov2_vitb14", 4),
    ("cifar10", "dinov2_vitb14", 25),
    ("cifar10", "dinov2_vitb14", 100),
    ("cifar10", "dinov2_vitb14", 400),
    ("cifar100", "clip_vitb16", 4),
    ("cifar100", "clip_vitb16", 100),
    ("cifar100", "dino_vitb16", 4),
    ("cifar100", "dino_vitb16", 100),
    ("cifar100", "dinov2_vitb14", 4),
    ("cifar100", "dinov2_vitb14", 25),
    ("cifar100", "dinov2_vitb14", 100),
    ("cub200", "clip_vitb16", 5),
    ("cub200", "dino_vitb16", 5),
    ("cub200", "dinov2_vitb14", 5),
    ("cub200", "dinov2_vitb14", 15),
    ("eurosat", "clip_vitb16", 4),
    ("eurosat", "dino_vitb16", 4),
    ("eurosat", "dinov2_vitb14", 4),
    ("eurosat", "dinov2_vitb14", 25),
    ("eurosat", "dinov2_vitb14", 100),
}


# Cells extended after an initially significant smaller-k result.  The
# screening-stage test uses all seeds available before this set was added;
# confirmatory inference uses ONLY these independently added seeds.
CONFIRMATORY: dict[tuple[DatasetName, BackboneName, int], set[int]] = {
    ("cifar100", "dinov2_vitb14", 4): {1213, 1415, 1617, 1819, 2021},
    ("cifar10", "clip_vitb16", 400): {789, 1011, 1213, 1415, 1617, 1819, 2021},
    ("cub200", "dino_vitb16", 5): {789, 1011, 1213, 1415, 1617, 1819, 2021},
    ("cifar100", "dino_vitb16", 100): {789, 1011, 1213, 1415, 1617, 1819, 2021},
    ("cifar100", "clip_vitb16", 100): {789, 1011, 1213, 1415, 1617, 1819, 2021},
}

CellKey: TypeAlias = tuple[DatasetName, BackboneName, int]
RunCells: TypeAlias = dict[CellKey, dict[str, dict[int, float]]]


class StatsRow(TypedDict, total=False):
    """Store one complete or exploratory paired-analysis cell.

    Notes:
        Incomplete stages use ``None`` for an unavailable test or adjusted
        probability. ``n_screening`` and ``n_confirmatory`` preserve the actual
        family membership needed to interpret exploratory output.
    """

    dataset: DatasetName
    backbone: BackboneName
    labels_per_class: int
    n_seeds: int
    seeds: list[int]
    n_screening: int
    screening_seeds: list[int]
    n_confirmatory: int
    confirmatory_seeds: list[int]
    confirmatory: bool
    p_screening: float | None
    p_confirm: float | None
    p_pooled: float
    full_mean: float
    full_std: float
    sup_mean: float
    sup_std: float
    diff: float
    ci95: list[float]
    p_tost_pooled: float
    q_map: float | None
    q_confirm: float | None


def collect_runs(results_root: Path = RESULTS_ROOT) -> RunCells:
    """Collect canonical paired run accuracies from the result tree.

    Args:
        results_root: Root containing dataset/backbone/budget result folders.

    Returns:
        Mapping from registered cell identity to config, seed, and accuracy.

    Raises:
        ValueError: If a selected primary run has malformed metadata, invalid
            values, a duplicate seed, or a path inconsistent with its identity.
        OSError: If a selected result cannot be read.

    Notes:
        Only canonical ``full`` and ``supervised_only`` records are included;
        tagged robustness and no-validation runs remain outside this family.
        JSON values are narrowed only after runtime type and range checks.
    """
    cells: defaultdict[CellKey, defaultdict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for f in Path(results_root).glob("*/*/n*/*_s*.json"):
        try:
            raw_record: object = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read run record {f}: {exc}") from exc
        if not isinstance(raw_record, dict) or not all(isinstance(key, str) for key in raw_record):
            raise ValueError(f"Invalid primary run metadata in {f}: expected a JSON object")
        r = cast(dict[str, object], raw_record)
        tag = r.get("tag")
        if tag not in ("full", "supervised_only"):
            continue
        dataset = r.get("dataset")
        backbone = r.get("backbone")
        budget = r.get("labels_per_class")
        seed_value = r.get("seed")
        accuracy_value = r.get("test_acc")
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
            raise ValueError(f"Invalid primary run metadata in {f}")
        key: CellKey = (dataset, backbone, budget)
        seed = seed_value
        test_acc = float(accuracy_value)
        if seed < 0 or not math.isfinite(test_acc) or not 0 <= test_acc <= 100:
            raise ValueError(f"Invalid seed or test accuracy in {f}")
        expected_path = (
            Path(results_root) / dataset / backbone / f"n{budget}" / f"{tag}_s{seed}.json"
        )
        if f.resolve() != expected_path.resolve():
            raise ValueError(f"Run metadata does not match result path: {f}")
        if seed in cells[key][tag]:
            raise ValueError(f"Duplicate primary run for {key}/{tag}/seed={seed}")
        cells[key][tag][seed] = test_acc
    return {key: dict(configs) for key, configs in cells.items()}


def validate_primary_matrix(cells: RunCells, allow_incomplete: bool = False) -> list[str]:
    """Check paired seeds and prespecified screening/follow-up coverage.

    Args:
        cells: Collected result mapping to validate against the 24-cell protocol.
        allow_incomplete: Return issues for exploratory summaries instead of
            rejecting the matrix.

    Returns:
        Diagnostic messages for missing, unexpected, unpaired, or undersized
        screening and confirmatory groups.

    Raises:
        ValueError: If any issue exists and incomplete analysis was not enabled.

    Notes:
        Strict mode protects the prespecified confirmatory workflow. The
        exploratory path preserves the diagnostics so downstream output can
        report observed and expected family sizes explicitly.
    """
    actual = set(cells)
    missing = sorted(EXPECTED_PRIMARY_CELLS - actual)
    unexpected = sorted(actual - EXPECTED_PRIMARY_CELLS)
    errors = []
    if missing:
        errors.append(f"missing primary cells: {missing}")
    if unexpected:
        errors.append(f"unexpected primary cells: {unexpected}")
    for key in sorted(actual & EXPECTED_PRIMARY_CELLS):
        arms = cells[key]
        if set(arms.get("full", {})) != set(arms.get("supervised_only", {})):
            errors.append(f"unmatched seeds for {key}")
        confirmatory = CONFIRMATORY.get(key, set())
        present = set(arms.get("full", {}))
        if len(present) < 2:
            errors.append(f"fewer than two paired seeds for {key}")
        if confirmatory and not confirmatory.issubset(present):
            errors.append(
                f"incomplete confirmatory seeds for {key}: {sorted(confirmatory - present)}"
            )
        if confirmatory and len(present - confirmatory) < 2:
            errors.append(f"fewer than two screening seeds for {key}")
    if errors and not allow_incomplete:
        raise ValueError("Primary statistics validation failed: " + "; ".join(errors))
    return errors


def paired_stats(
    d: NDArray[np.floating], delta: float
) -> tuple[float, tuple[float, float], float, float]:
    """Compute paired inference and equivalence estimates from differences.

    Args:
        d: Finite paired differences in accuracy percentage points, shaped
            ``[paired_observation]``.
        delta: Positive equivalence margin in percentage points.

    Returns:
        Mean difference, two-sided 95% confidence interval, paired t-test
        probability, and TOST equivalence probability.

    Raises:
        ValueError: If values are non-finite, the margin is invalid, or fewer
            than two paired observations are supplied.

    Notes:
        Zero variance is handled by the limiting one-sided test probabilities;
        a boundary difference receives 0.5 for the limiting TOST probability.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    if not np.isfinite(d).all():
        raise ValueError("paired_stats requires finite differences")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite positive margin")
    if n < 2:
        raise ValueError("paired_stats requires at least two paired values")
    mean_d = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / np.sqrt(n)
    df = n - 1
    if se == 0:
        # In the zero-variance limit, a non-zero constant difference is
        # infinitely separated from zero.  TOST is equivalent only when the
        # constant lies strictly inside the equivalence interval; at a
        # boundary the limiting one-sided p-value is 0.5.
        p_paired = 1.0 if mean_d == 0 else 0.0
        if abs(mean_d) < delta:
            p_tost = 0.0
        elif abs(mean_d) > delta:
            p_tost = 1.0
        else:
            p_tost = 0.5
        return mean_d, (mean_d, mean_d), p_paired, p_tost
    t_crit = stats.t.ppf(0.975, df)
    ci = (mean_d - t_crit * se, mean_d + t_crit * se)
    p_paired = float(stats.ttest_rel(d, np.zeros(n)).pvalue)
    p_lower = stats.t.sf((mean_d + delta) / se, df)  # H0: d <= -delta
    p_upper = stats.t.cdf((mean_d - delta) / se, df)  # H0: d >= +delta
    return mean_d, ci, p_paired, float(max(p_lower, p_upper))


def benjamini_hochberg(pvals: list[float]) -> NDArray[np.float64]:
    """Adjust one available family of p-values using Benjamini-Hochberg.

    Args:
        pvals: Finite probabilities in the closed unit interval.

    Returns:
        Float64 adjusted values in the same order as the input family.

    Raises:
        ValueError: If a probability is non-finite, outside ``[0, 1]``, or the
            input is not one-dimensional.

    Notes:
        The monotone reverse cumulative minimum ensures adjusted q-values do
        not decrease when moving from more to less significant ranked tests.
    """
    p = np.asarray(pvals, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be a finite one-dimensional sequence in [0, 1]")
    m = len(p)
    order = np.argsort(p)
    q = np.empty(m)
    prev = 1.0
    for rank_from_end, idx in enumerate(order[::-1]):
        rank = m - rank_from_end
        prev = min(prev, p[idx] * m / rank)
        q[idx] = prev
    return q


def format_probability(value: float | None) -> str:
    """Render an optional probability consistently in exploratory tables.

    Args:
        value: Probability from an estimable test, or ``None`` when unavailable.

    Returns:
        Three decimal places for numeric values, otherwise the explicit ``N/A``.

    Notes:
        The marker prevents a missing test from being mistaken for a zero p-value.
    """
    return f"{value:.3f}" if value is not None else "N/A"


def main() -> None:
    """Validate primary results and optionally write paired-analysis outputs.

    Returns:
        ``None`` after printing results and optionally writing JSON and LaTeX.

    Raises:
        SystemExit: Through argparse when the design is invalid or an
            exploratory output path could overwrite committed results.

    Notes:
        Complete analyses preserve the established output schema. Partial
        analyses are opt-in, skip cells with fewer than two pooled pairs,
        report unavailable tests as JSON null and table ``N/A``, and are marked
        exploratory with observed and expected screening/confirmatory family
        sizes. BH adjustment runs only over available tests at each stage.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--delta", type=float, default=0.5, help="TOST equivalence margin in percentage points"
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="optional directory for generated summary and LaTeX table; omitted means read-only",
    )
    ap.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_ROOT,
        help="directory containing result JSON inputs (default: repository results/)",
    )
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="allow partial exploratory input; output must be outside results/",
    )
    args = ap.parse_args()

    results_root = args.results_root.resolve()
    cells = collect_runs(results_root)
    problems = validate_primary_matrix(cells, allow_incomplete=args.allow_incomplete)
    if problems and args.output_dir is not None:
        if (
            args.output_dir.resolve() == results_root
            or results_root in args.output_dir.resolve().parents
        ):
            ap.error("--allow-incomplete output must not be written under results/")
    rows: list[StatsRow] = []
    for key in sorted(cells, key=lambda k: (k[0], k[1], k[2])):
        dataset, backbone, pc = key
        cfgs = cells[key]
        if "full" not in cfgs or "supervised_only" not in cfgs:
            continue
        seeds = sorted(set(cfgs["full"]) & set(cfgs["supervised_only"]))
        if len(seeds) < 2:
            continue
        a = np.array([cfgs["full"][s] for s in seeds])  # SSL
        b = np.array([cfgs["supervised_only"][s] for s in seeds])  # supervised
        pooled_d = a - b
        mean_d, ci, p_pooled, p_tost = paired_stats(pooled_d, args.delta)
        conf_seeds = CONFIRMATORY.get(key)
        if conf_seeds:
            cs = sorted(conf_seeds & set(seeds))
            ss = sorted(set(seeds) - set(cs))
            if len(cs) >= 2:
                ac = np.array([cfgs["full"][s] for s in cs])
                bc = np.array([cfgs["supervised_only"][s] for s in cs])
                p_confirm = paired_stats(ac - bc, args.delta)[2]
            else:
                p_confirm = None
        else:
            ss = seeds
            cs = []
            p_confirm = None
        screening_d = np.array([cfgs["full"][s] - cfgs["supervised_only"][s] for s in ss])
        p_screening = paired_stats(screening_d, args.delta)[2] if len(ss) >= 2 else None
        rows.append(
            dict(
                dataset=dataset,
                backbone=backbone,
                labels_per_class=pc,
                n_seeds=len(seeds),
                seeds=seeds,
                n_screening=len(ss),
                screening_seeds=ss,
                n_confirmatory=len(cs),
                confirmatory_seeds=cs,
                confirmatory=bool(conf_seeds),
                p_screening=p_screening,
                p_confirm=p_confirm,
                p_pooled=p_pooled,
                full_mean=float(a.mean()),
                full_std=float(a.std(ddof=1)),
                sup_mean=float(b.mean()),
                sup_std=float(b.std(ddof=1)),
                diff=mean_d,
                ci95=[float(ci[0]), float(ci[1])],
                p_tost_pooled=p_tost,
            )
        )

    # Two-stage multiplicity control:
    #   q_map: BH across the 24 conditions-map hypotheses using original
    #          screening-stage p-values only
    #   q_confirm: BH across the five adaptive follow-up tests
    #          (added-seeds-only p-values)
    # Displayed q per row: q_confirm for confirmatory rows, else q_map.
    screening_rows = [r for r in rows if r["p_screening"] is not None]
    screening_p_values: list[float] = []
    for row in screening_rows:
        screening_p = row["p_screening"]
        assert screening_p is not None
        screening_p_values.append(screening_p)
    q_map = benjamini_hochberg(screening_p_values)
    conf_rows = [r for r in rows if r["confirmatory"] and r["p_confirm"] is not None]
    confirmatory_p_values: list[float] = []
    for row in conf_rows:
        confirmatory_p = row["p_confirm"]
        assert confirmatory_p is not None
        confirmatory_p_values.append(confirmatory_p)
    q_conf = benjamini_hochberg(confirmatory_p_values)
    for r, q in zip(screening_rows, q_map):
        r["q_map"] = float(q)
    for r, q in zip(conf_rows, q_conf):
        r["q_confirm"] = float(q)
    for r in rows:
        r.setdefault("q_map", None)
        r.setdefault("q_confirm", None)

    tex_rows = []
    for r in rows:
        p_display = r["p_confirm"] if r["confirmatory"] else r["p_screening"]
        q_display = r["q_confirm"] if r["confirmatory"] else r["q_map"]
        tex_rows.append(
            f"{DATASET_LABELS[r['dataset']]} & {BACKBONE_LABELS[r['backbone']]} & "
            f"{r['labels_per_class']} & {r['n_seeds']} & "
            f"{r['full_mean']:.2f}$\\pm${r['full_std']:.2f} & "
            f"{r['sup_mean']:.2f}$\\pm${r['sup_std']:.2f} & "
            f"{r['diff']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] & "
            f"{format_probability(p_display)} & {format_probability(q_display)} & "
            f"{r['p_tost_pooled']:.3f} \\\\"
        )
        print(
            f"{r['dataset']:9s} {r['backbone']:14s} n={r['labels_per_class']:<4d} "
            f"k={r['n_seeds']:<2d} "
            f"SSL {r['full_mean']:6.2f}±{r['full_std']:5.2f}  "
            f"sup {r['sup_mean']:6.2f}±{r['sup_std']:5.2f}  "
            f"Δ {r['diff']:+6.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]  "
            f"p_screen={format_probability(r['p_screening'])} "
            f"p_confirm={r['p_confirm'] if r['p_confirm'] is not None else '-'} "
            f"q_map={format_probability(r['q_map'])} "
            f"q_confirm={r.get('q_confirm', '-')} "
            f"tost_pooled={r['p_tost_pooled']:.3f}"
        )

    if args.output_dir is None:
        print(f"\nValidated and calculated {len(rows)} cells (read-only; no files written).")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(
            args.output_dir / "stats_summary.json",
            json.dumps(
                dict(
                    delta_pp=args.delta,
                    design="paired-by-seed",
                    correction="benjamini-hochberg",
                    cells=rows,
                    **(
                        {
                            "analysis_status": "exploratory_incomplete",
                            "family_sizes": {
                                "screening_expected": len(EXPECTED_PRIMARY_CELLS),
                                "screening_observed": len(screening_rows),
                                "confirmatory_expected": len(CONFIRMATORY),
                                "confirmatory_observed": len(conf_rows),
                            },
                        }
                        if problems
                        else {}
                    ),
                ),
                indent=2,
            )
            + "\n",
        )
        _atomic_write(args.output_dir / "stats_table.tex", "\n".join(tex_rows) + "\n")
        print(f"\nWrote {len(rows)} cells to {args.output_dir}")


def _atomic_write(path: Path, text: str) -> None:
    """Atomically replace a text artifact after flushing its full contents.

    Args:
        path: Destination file path; its parent directory must exist.
        text: Complete UTF-8 text to store.

    Returns:
        ``None`` once the temporary file has replaced the destination.

    Raises:
        OSError: If the destination cannot be written or replaced.

    Notes:
        The temporary file is colocated with the destination and fsynced
        before replacement so readers never observe a truncated report.
    """
    path = Path(path)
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


if __name__ == "__main__":
    main()
