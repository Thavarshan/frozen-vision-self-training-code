#!/usr/bin/env python3
"""Correlational validation of the feature-space diagnostics.

For each of the 12 dataset x backbone pairs (one point each, using the
LOWEST-budget cell so feature measurements are not reused across points):
- Delta = mean paired difference (SSL - supervised) from stats_summary.json
- feature gaps from the available caches, or from the already committed
  diagnostic measurements when caches are unavailable

Reports Spearman rho (with p) for Delta vs full-data gap and vs low-budget
gap, plus leave-one-dataset-out and leave-one-backbone-out ranges.

Outputs results/diagnostics_correlation.json.

Usage: python code/correlate_diagnostics.py

Notes:
    When local feature caches are absent, the analysis reuses the previously
    committed feature-only measurements and refreshes only outcome deltas from
    the current paired-statistics summary.
"""

import argparse
import json
import math
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from ssl_lib.backbones import BACKBONES
from ssl_lib.extract import DATASETS
from ssl_lib.types import BackboneName, DatasetName

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_ROOT: Path = PROJECT_ROOT / "results"
FEATURES_ROOT: Path = PROJECT_ROOT / "data" / "features"

LOWBUDGET_SEEDS: list[int] = [42, 123, 456, 789, 1011]


class DiagnosticPoint(TypedDict):
    """Store one outcome/feature-gap point in the diagnostic correlation.

    Notes:
        Gap and outcome values are percentage-point differences. One point is
        used per dataset/backbone pair at that pair's lowest available budget.
    """

    dataset: DatasetName
    backbone: BackboneName
    labels_per_class: int
    delta: float
    gap_full: float
    knn_lowbudget: float
    linear_lowbudget: float
    gap_lowbudget: float


class FeatureGap(TypedDict):
    """Hold validated full-data feature metrics for one encoder pair.

    Notes:
        The derived gap is ``linear_probe_acc - knn20_acc`` in percentage
        points; the full feature-analysis record remains untouched on disk.
    """

    dataset: DatasetName
    backbone: BackboneName
    knn20_acc: float
    linear_probe_acc: float


class DeltaCell(TypedDict):
    """Hold the validated paired outcome values used by this analysis.

    Notes:
        ``diff`` is the mean SSL-minus-supervised accuracy difference in
        percentage points for the lowest-budget cell.
    """

    dataset: DatasetName
    backbone: BackboneName
    labels_per_class: int
    diff: float


def _read_json(path: Path) -> object:
    """Read one JSON artifact without trusting its decoded Python shape.

    Args:
        path: Committed statistics or feature-analysis JSON path.

    Returns:
        Decoded JSON value kept as ``object`` until the relevant schema is checked.

    Raises:
        ValueError: If the file is not valid JSON.
        OSError: If the file cannot be read.

    Notes:
        Keeping parser output as ``object`` prevents the JSON library's dynamic
        return type from leaking ``Any`` into static analysis code.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc


def _string_mapping(value: object, description: str) -> dict[str, object]:
    """Validate a JSON object and narrow its keys to strings.

    Args:
        value: Untrusted decoded JSON value.
        description: Context included in the validation error.

    Returns:
        String-keyed mapping suitable for field-by-field validation.

    Raises:
        ValueError: If the value is not a JSON object with string keys.

    Notes:
        JSON object keys are strings by specification. The local cast reflects
        that runtime guarantee only after both mapping and key checks succeed.
    """
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{description} must be a JSON object with string keys")
    return cast(dict[str, object], value)


def _record_identity(
    record: dict[str, object], description: str
) -> tuple[DatasetName, BackboneName]:
    """Validate and narrow one dataset/backbone identity from JSON.

    Args:
        record: String-keyed JSON object whose identity is being checked.
        description: Context included in the validation error.

    Returns:
        Registered dataset and backbone literal values.

    Raises:
        ValueError: If either identifier is missing, mistyped, or unregistered.

    Notes:
        Registry membership narrows these external strings before they are used
        as dictionary keys or filesystem/cache identifiers.
    """
    dataset = record.get("dataset")
    backbone = record.get("backbone")
    if not isinstance(dataset, str) or dataset not in DATASETS:
        raise ValueError(f"{description} has an unknown dataset")
    if not isinstance(backbone, str) or backbone not in BACKBONES:
        raise ValueError(f"{description} has an unknown backbone")
    return dataset, backbone


def _finite_number(record: dict[str, object], field: str, description: str) -> float:
    """Validate one finite JSON number and normalize it to Python ``float``.

    Args:
        record: String-keyed JSON object containing the requested field.
        field: Metric key whose value must be numeric and finite.
        description: Context included in the validation error.

    Returns:
        Finite floating-point metric value.

    Raises:
        ValueError: If the field is absent, boolean, non-numeric, or non-finite.

    Notes:
        Booleans are excluded explicitly because Python treats them as integers,
        but they are not valid scientific estimates or probabilities.
    """
    value = record.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{description} field {field!r} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{description} field {field!r} must be finite")
    return number


def _positive_budget(record: dict[str, object], description: str) -> int:
    """Validate a positive integer label budget from a statistics row.

    Args:
        record: String-keyed JSON object containing ``labels_per_class``.
        description: Context included in the validation error.

    Returns:
        Positive integer labels-per-class budget.

    Raises:
        ValueError: If the budget is absent or not a positive non-boolean integer.

    Notes:
        The value later selects the lowest-budget cell, so accepting a float or
        boolean could silently change the outcome/feature pairing.
    """
    value = record.get("labels_per_class")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{description} has an invalid labels-per-class budget")
    return value


def feature_measurements() -> dict[tuple[DatasetName, BackboneName], FeatureGap]:
    """Load and validate committed full-data feature-analysis measurements.

    Returns:
        Map from registered dataset/backbone pair to kNN and linear metrics.

    Raises:
        ValueError: If the JSON shape, identity, or metric values are invalid.
        OSError: If the committed analysis file cannot be read.

    Notes:
        The derived-analysis input is validated before it enters the typed
        mapping; all unrelated saved fields remain unchanged on disk.
    """
    raw_rows = _read_json(RESULTS_ROOT / "feature_analysis.json")
    if not isinstance(raw_rows, list):
        raise ValueError("feature analysis artifact must contain a JSON array")
    rows: dict[tuple[DatasetName, BackboneName], FeatureGap] = {}
    for index, raw_row in enumerate(raw_rows):
        description = f"feature-analysis row {index}"
        row = _string_mapping(raw_row, description)
        dataset, backbone = _record_identity(row, description)
        key = (dataset, backbone)
        if key in rows:
            raise ValueError(f"duplicate {description} identity: {key}")
        rows[key] = {
            "dataset": dataset,
            "backbone": backbone,
            "knn20_acc": _finite_number(row, "knn20_acc", description),
            "linear_probe_acc": _finite_number(row, "linear_probe_acc", description),
        }
    return rows


def paired_delta_cells() -> list[DeltaCell]:
    """Load and validate the paired-statistics rows used for outcome deltas.

    Returns:
        Every validated registered dataset/backbone/budget analysis row.

    Raises:
        ValueError: If the summary shape, identity, budget, or mean difference is invalid.
        OSError: If the committed summary cannot be read.

    Notes:
        All input rows are retained so ``main`` can select each pair's lowest
        budget explicitly after schema validation.
    """
    raw_summary = _string_mapping(
        _read_json(RESULTS_ROOT / "stats_summary.json"), "statistics summary"
    )
    raw_cells = raw_summary.get("cells")
    if not isinstance(raw_cells, list):
        raise ValueError("statistics summary must contain a cells array")
    rows: list[DeltaCell] = []
    identities: set[tuple[DatasetName, BackboneName, int]] = set()
    for index, raw_cell in enumerate(raw_cells):
        description = f"statistics cell {index}"
        cell = _string_mapping(raw_cell, description)
        dataset, backbone = _record_identity(cell, description)
        budget = _positive_budget(cell, description)
        identity = (dataset, backbone, budget)
        if identity in identities:
            raise ValueError(f"duplicate {description} identity: {identity}")
        identities.add(identity)
        rows.append(
            {
                "dataset": dataset,
                "backbone": backbone,
                "labels_per_class": budget,
                "diff": _finite_number(cell, "diff", description),
            }
        )
    return rows


def lowbudget_diagnostics(
    dataset: DatasetName, backbone: BackboneName, per_class: int
) -> tuple[float, float]:
    """Estimate label-honest kNN and linear-probe scores for low budgets.

    Args:
        dataset: Registered dataset identifier.
        backbone: Encoder whose local feature cache should be evaluated.
        per_class: Labelled examples per class used as CV fold count.

    Returns:
        Mean kNN and linear-probe accuracies in percentage points across seeds.

    Raises:
        ValueError: If the feature cache is invalid or CV inputs are malformed.
        OSError: If required cache files cannot be read.

    Notes:
        Each estimator uses stratified cross-validation only within the
        low-budget labelled subset. For ``n_splits=per_class``, each fold holds
        out one image per class; validation and test labels are never used.
        The metric is recomputed per fixed seed and then averaged.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from ssl_lib.datasets import budget_split
    from ssl_lib.extract import load_features

    f = load_features(dataset, backbone)
    knn_accs, lin_accs = [], []
    k = max(1, min(5, per_class - 1))
    cv_splits = per_class
    for seed in LOWBUDGET_SEEDS:
        lab_idx, _ = budget_split(f["y_train"], per_class, seed)
        X, y = f["X_train"][lab_idx], f["y_train"][lab_idx]
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        knn_accs.append(100.0 * cross_val_score(knn, normalize(X), y, cv=cv, n_jobs=-1).mean())
        lr = LogisticRegression(max_iter=2000, C=1.0)
        lin_accs.append(100.0 * cross_val_score(lr, X, y, cv=cv, n_jobs=-1).mean())
    return float(np.mean(knn_accs)), float(np.mean(lin_accs))


def committed_measurements() -> dict[tuple[DatasetName, BackboneName], DiagnosticPoint]:
    """Load feature measurements from the committed diagnostic output.

    Returns:
        Mapping from registered dataset/backbone keys to validated prior points.

    Raises:
        OSError: If the committed diagnostic JSON cannot be read.
        ValueError: If its point list or any identity/metric field is malformed.

    Notes:
        The prior delta values are deliberately ignored because main() replaces
        them using the newly read paired-statistics summary.
    """
    old = _string_mapping(
        _read_json(RESULTS_ROOT / "diagnostics_correlation.json"),
        "committed diagnostic artifact",
    )
    raw_points = old.get("points")
    if not isinstance(raw_points, list):
        raise ValueError("committed diagnostic artifact must contain a points list")
    points: dict[tuple[DatasetName, BackboneName], DiagnosticPoint] = {}
    for index, raw_point in enumerate(raw_points):
        description = f"committed diagnostic point {index}"
        point = _string_mapping(raw_point, description)
        dataset, backbone = _record_identity(point, description)
        budget = _positive_budget(point, description)
        key = (dataset, backbone)
        if key in points:
            raise ValueError(f"duplicate {description} identity: {key}")
        points[key] = {
            "dataset": dataset,
            "backbone": backbone,
            "labels_per_class": budget,
            "delta": _finite_number(point, "delta", description),
            "gap_full": _finite_number(point, "gap_full", description),
            "knn_lowbudget": _finite_number(point, "knn_lowbudget", description),
            "linear_lowbudget": _finite_number(point, "linear_lowbudget", description),
            "gap_lowbudget": _finite_number(point, "gap_lowbudget", description),
        }
    return points


def main() -> None:
    """Recompute diagnostic correlations and write the derived JSON summary.

    Returns:
        ``None`` after persisting the correlation report under ``results/``.

    Raises:
        OSError: If a summary or committed measurement cannot be read/written.
        ValueError: If required feature or paired-statistics content is invalid.

    Notes:
        The analysis uses the lowest-budget result per dataset/backbone pair.
        Existing low-budget measurements are retained only when caches are
        unavailable; outcome deltas are refreshed from the current summary.
        Spearman correlations are descriptive and include leave-one-group-out
        sensitivity estimates to expose dependence on one dataset or encoder.
    """
    global RESULTS_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_ROOT,
        help="directory containing and receiving diagnostic JSON files",
    )
    args = parser.parse_args()
    RESULTS_ROOT = args.results_root.resolve()
    stats_cells = paired_delta_cells()
    feats = feature_measurements()
    committed = committed_measurements()
    caches_available = all(
        (FEATURES_ROOT / ds / bb / "train.npz").exists()
        and (FEATURES_ROOT / ds / bb / "test.npz").exists()
        for ds, bb in feats
    )

    # one point per dataset x backbone: the lowest-budget cell
    lowest: dict[tuple[DatasetName, BackboneName], DeltaCell] = {}
    for c in stats_cells:
        key = (c["dataset"], c["backbone"])
        if key not in lowest or c["labels_per_class"] < lowest[key]["labels_per_class"]:
            lowest[key] = c

    points: list[DiagnosticPoint] = []
    for (ds, bb), c in sorted(lowest.items()):
        fa = feats[(ds, bb)]
        gap_full = fa["linear_probe_acc"] - fa["knn20_acc"]
        if caches_available:
            print(f"{ds}/{bb} n={c['labels_per_class']}: estimating low-budget diagnostics ...")
            knn_lb, lin_lb = lowbudget_diagnostics(ds, bb, c["labels_per_class"])
        else:
            # No feature caches are committed in this checkout.  Preserve the
            # already committed low-budget measurements and replace only the
            # stale outcome delta from stats_summary.json.
            prior = committed[(ds, bb)]
            knn_lb, lin_lb = prior["knn_lowbudget"], prior["linear_lowbudget"]
            print(
                f"{ds}/{bb} n={c['labels_per_class']}: reusing committed "
                "feature-gap measurements (feature caches unavailable)"
            )
        points.append(
            dict(
                dataset=ds,
                backbone=bb,
                labels_per_class=c["labels_per_class"],
                delta=c["diff"],
                gap_full=gap_full,
                knn_lowbudget=knn_lb,
                linear_lowbudget=lin_lb,
                gap_lowbudget=lin_lb - knn_lb,
            )
        )
        print(f"  Δ={c['diff']:+.2f}  gap_full={gap_full:.2f}  gap_lowbudget={lin_lb - knn_lb:.2f}")

    deltas = np.array([p["delta"] for p in points])
    gaps_full = np.array([p["gap_full"] for p in points])
    gaps_lb = np.array([p["gap_lowbudget"] for p in points])

    rho_full, p_full = spearmanr(deltas, gaps_full)
    rho_lb, p_lb = spearmanr(deltas, gaps_lb)

    def loo(field: str, values: NDArray[np.floating]) -> dict[str, float]:
        """Recalculate Spearman rho after leaving out each category in turn.

        Args:
            field: Point key identifying the dataset or backbone category.
            values: Numeric feature-gap vector aligned with the ``deltas`` array.

        Returns:
            Category-to-correlation mapping for leave-one-category-out subsets.

        Notes:
            A subset is reported only when at least four points remain, avoiding
            unstable correlation estimates from smaller groups.
        """
        out: dict[str, float] = {}
        categories = [p["dataset"] if field == "dataset" else p["backbone"] for p in points]
        for v in sorted(set(categories)):
            mask = np.array([category != v for category in categories])
            if mask.sum() >= 4:
                r, _ = spearmanr(deltas[mask], values[mask])
                out[v] = float(r)
        return out

    loo_dataset = loo("dataset", gaps_full)
    loo_backbone = loo("backbone", gaps_full)
    result = dict(
        n_points=len(points),
        points=points,
        spearman_full=dict(rho=float(rho_full), p=float(p_full)),
        spearman_lowbudget=dict(rho=float(rho_lb), p=float(p_lb)),
        loo_dataset_full=loo_dataset,
        loo_backbone_full=loo_backbone,
        measurement_source=(
            "feature caches; low-budget diagnostics recomputed"
            if caches_available
            else "committed feature_analysis.json and committed low-budget "
            "diagnostic measurements; deltas refreshed from stats_summary.json"
        ),
    )
    (RESULTS_ROOT / "diagnostics_correlation.json").write_text(json.dumps(result, indent=2))
    print(f"\nSpearman(Δ, full gap):       rho={rho_full:+.2f}  p={p_full:.4f}")
    print(f"Spearman(Δ, low-budget gap): rho={rho_lb:+.2f}  p={p_lb:.4f}")
    print(
        f"LOO dataset rho range:  {min(loo_dataset.values()):+.2f} "
        f"to {max(loo_dataset.values()):+.2f}"
    )
    print(
        f"LOO backbone rho range: {min(loo_backbone.values()):+.2f} "
        f"to {max(loo_backbone.values()):+.2f}"
    )
    print("Wrote results/diagnostics_correlation.json")


if __name__ == "__main__":
    main()
