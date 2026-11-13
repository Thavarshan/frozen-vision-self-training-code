"""Typed adapters for metrics returned by the scikit-learn API.

The project relies on ``classification_report`` for the same established
precision, recall, F1, and support values used by its saved records. This
module validates the dynamic output shape and gives callers a stable mapping.
"""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.metrics import classification_report

from .types import (
    ClassificationMetricValue,
    ClassificationReport,
)


def classification_report_dict(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    labels: Sequence[int] | None = None,
    target_names: Sequence[str] | None = None,
    digits: int = 4,
    zero_division: int = 0,
) -> ClassificationReport:
    """Return a validated dictionary form of scikit-learn classification metrics.

    Args:
        y_true: Ground-truth integer labels in evaluation order.
        y_pred: Predicted integer labels aligned with ``y_true``.
        labels: Optional explicit category order for the report.
        target_names: Optional display names aligned with ``labels``.
        digits: Decimal precision requested for formatted report values.
        zero_division: Value to use for undefined precision or recall.

    Returns:
        Mapping from class or aggregate name to numeric metrics or an aggregate
        scalar accuracy value. Integer support values remain integers.

    Raises:
        TypeError: If the installed library returns an unexpected output shape.
        ValueError: If prediction and target sequences have different lengths.

    Notes:
        The output is validated before entering result TypedDicts. No metric
        formula is reimplemented here, preserving scikit-learn's current
        report semantics and the established saved-result schema.
    """
    if len(y_true) != len(y_pred):
        raise ValueError("classification targets and predictions must have equal lengths")
    raw_report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        digits=digits,
        output_dict=True,
        zero_division=zero_division,
    )
    if not isinstance(raw_report, dict):
        raise TypeError("scikit-learn did not return a classification-report mapping")

    report: ClassificationReport = {}
    for raw_name, raw_metrics in raw_report.items():
        if not isinstance(raw_name, str):
            raise TypeError("classification-report keys must be strings")
        if isinstance(raw_metrics, dict):
            metrics: dict[str, ClassificationMetricValue] = {}
            for raw_metric_name, raw_value in raw_metrics.items():
                if (
                    not isinstance(raw_metric_name, str)
                    or not isinstance(raw_value, (int, float))
                    or isinstance(raw_value, bool)
                ):
                    raise TypeError("classification-report metrics must be numeric")
                metrics[raw_metric_name] = raw_value
            report[raw_name] = metrics
        elif isinstance(raw_metrics, (int, float)) and not isinstance(raw_metrics, bool):
            report[raw_name] = raw_metrics
        else:
            raise TypeError("classification-report entries must be metric mappings or numbers")
    return report


def f1_score(report: ClassificationReport, section: str) -> float:
    """Read a finite-shaped F1 value from a class or aggregate report row.

    Args:
        report: Validated scikit-learn classification report.
        section: Class label or aggregate row such as ``macro avg``.

    Returns:
        F1 score stored in the selected row.

    Raises:
        ValueError: If the row is missing or has no numeric F1 value.

    Notes:
        Scores are proportions in [0, 1], matching scikit-learn's report
        dictionary. Displayed test accuracy elsewhere remains a percentage.
    """
    row = report.get(section)
    if not isinstance(row, dict):
        raise ValueError(f"classification report is missing metric row {section!r}")
    value = row.get("f1-score")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"classification report row {section!r} has no numeric F1 score")
    return float(value)


def per_class_f1_scores(
    report: ClassificationReport, class_names: Sequence[str]
) -> dict[str, float]:
    """Select per-class F1 values for class names represented in the report.

    Args:
        report: Validated scikit-learn classification report.
        class_names: Ordered display names for the experiment's categories.

    Returns:
        Present class names mapped to their F1 proportions.

    Raises:
        ValueError: If any included class row lacks a numeric F1 value.

    Notes:
        Missing names are skipped to preserve the existing behavior for
        categories absent from a prediction/target subset.
    """
    return {name: f1_score(report, name) for name in class_names if name in report}
