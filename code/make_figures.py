#!/usr/bin/env python3
"""Generate revision figures from the results tree.

Figure 1 (headline): budget_sweep.pdf — test accuracy vs labels-per-class,
SSL (full) vs supervised-only, one panel per dataset (DINOv2).
Figure 2: backbone_comparison.pdf — SSL-minus-supervised delta per backbone
at the Tier-2 cells, grouped bar chart.

Usage: python code/make_figures.py
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from ssl_lib.types import BackboneName, ConfigName, DatasetName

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
# distinct linestyle + marker so the figure survives grayscale and CVD
CONFIG_STYLE: dict[ConfigName, dict[str, str]] = {
    "full": dict(color="#1f77b4", marker="o", linestyle="-", label="SSL (pseudo-labelling)"),
    "supervised_only": dict(color="#d62728", marker="s", linestyle="--", label="Supervised-only"),
}
FigureKey: TypeAlias = tuple[DatasetName, BackboneName, int, ConfigName]
FigureCells: TypeAlias = dict[FigureKey, dict[int, float]]


def collect(results_root: Path = RESULTS_ROOT) -> FigureCells:
    """Collect and validate canonical run accuracies for figure generation.

    Args:
        results_root: Directory containing saved dataset/backbone result files.

    Returns:
        Mapping from cell/config identity to its finite per-seed accuracy values.

    Raises:
        ValueError: If selected result JSON or its cell identity is invalid.
        OSError: If a selected result file cannot be read.

    Notes:
        Only canonical ``full`` and ``supervised_only`` tags are included.
        Tagged robustness runs are omitted so the plotted groups match the
        primary paired-results comparison.
    """
    runs: defaultdict[FigureKey, dict[int, float]] = defaultdict(dict)
    for path in Path(results_root).glob("*/*/n*/*_s*.json"):
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
            raise ValueError(f"Invalid figure input JSON object: {path}")
        record = cast(dict[str, object], raw)
        tag = record.get("tag")
        if tag not in {"full", "supervised_only"}:
            continue
        dataset_value = record.get("dataset")
        backbone_value = record.get("backbone")
        budget_value = record.get("labels_per_class")
        seed_value = record.get("seed")
        accuracy_value = record.get("test_acc")
        if (
            dataset_value not in {"cifar10", "cifar100", "eurosat", "cub200"}
            or backbone_value not in {"dinov2_vitb14", "dino_vitb16", "clip_vitb16"}
            or isinstance(budget_value, bool)
            or not isinstance(budget_value, int)
            or isinstance(seed_value, bool)
            or not isinstance(seed_value, int)
            or isinstance(accuracy_value, bool)
            or not isinstance(accuracy_value, (int, float))
        ):
            raise ValueError(f"Invalid figure run identity or accuracy: {path}")
        dataset: DatasetName = dataset_value
        backbone: BackboneName = backbone_value
        config: ConfigName = tag
        seed = seed_value
        accuracy = float(accuracy_value)
        if seed < 0 or not np.isfinite(accuracy) or not 0 <= accuracy <= 100:
            raise ValueError(f"Invalid figure seed or accuracy: {path}")
        key = (
            dataset,
            backbone,
            budget_value,
            config,
        )
        if seed in runs[key]:
            raise ValueError(f"Duplicate figure input for {key}/seed={seed}")
        runs[key][seed] = accuracy
    return {key: dict(values) for key, values in runs.items()}


def budget_sweep(runs: FigureCells, output_dir: Path | None = None) -> None:
    """Draw accuracy against label budget for DINOv2 headline cells.

    Args:
        runs: Validated canonical observations grouped by seed.
        output_dir: Optional directory for PDF and PNG outputs.

    Returns:
        ``None`` after drawing and optionally saving the figure.

    Raises:
        OSError: If requested figure files cannot be written.

    Notes:
        Error bars show sample standard deviation across available seeds. The
        horizontal axis is logarithmic because registered budgets span multiple
        orders of magnitude; shaded bands repeat the same variability measure.
    """
    registered_datasets: list[DatasetName] = ["cifar10", "cifar100", "eurosat", "cub200"]
    datasets = [
        dataset
        for dataset in registered_datasets
        if any(k[0] == dataset and k[1] == "dinov2_vitb14" for k in runs)
    ]
    if not datasets:
        print("budget_sweep: no DINOv2 results yet")
        return
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.0 * len(datasets), 2.9), sharey=False)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        budgets = sorted({k[2] for k in runs if k[0] == ds and k[1] == "dinov2_vitb14"})
        for config, style in CONFIG_STYLE.items():
            means: list[float] = []
            stds: list[float] = []
            xs: list[int] = []
            for pc in budgets:
                seed_values = runs.get((ds, "dinov2_vitb14", pc, config))
                accs = list(seed_values.values()) if seed_values else None
                if not accs:
                    continue
                xs.append(pc)
                means.append(np.mean(accs))
                stds.append(np.std(accs, ddof=1) if len(accs) > 1 else 0)
            if not xs:
                continue
            means_array = np.asarray(means, dtype=float)
            stds_array = np.asarray(stds, dtype=float)
            ax.errorbar(xs, means_array, yerr=stds_array, capsize=3, lw=1.5, markersize=5, **style)
            ax.fill_between(
                xs,
                means_array - stds_array,
                means_array + stds_array,
                color=style["color"],
                alpha=0.12,
            )
        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Labels per class")
        ax.set_title(DATASET_LABELS[ds], fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Test accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06)
    )
    fig.tight_layout()
    if output_dir is not None:
        for ext in ["pdf", "png"]:
            fig.savefig(output_dir / f"budget_sweep.{ext}", bbox_inches="tight", dpi=200)
        print(f"wrote {output_dir}/budget_sweep.pdf/.png ({len(datasets)} panels)")
    else:
        print(f"computed budget sweep with {len(datasets)} panels; pass --output-dir to save")
    plt.close(fig)


def backbone_comparison(runs: FigureCells, output_dir: Path | None = None) -> None:
    """Draw paired SSL-minus-supervised deltas for alternate encoders.

    Args:
        runs: Validated canonical results grouped by condition and seed.
        output_dir: Optional directory for PDF and PNG output files.

    Returns:
        ``None`` after the plot is rendered and optionally saved.

    Raises:
        OSError: If requested figure files cannot be written.

    Notes:
        A condition contributes a mean only when both arms have at least two
        matched seeds. Error bars show the standard error of paired differences;
        absent cells remain visibly missing rather than receiving a zero delta.
    """
    cells = sorted({(k[0], k[2]) for k in runs if k[1] in ("clip_vitb16", "dino_vitb16")})
    if not cells:
        print("backbone_comparison: no Tier-2 results yet")
        return
    backbones: list[BackboneName] = ["dinov2_vitb14", "clip_vitb16", "dino_vitb16"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    width = 0.25
    xs = np.arange(len(cells))
    for i, bb in enumerate(backbones):
        deltas, errs = [], []
        for ds, pc in cells:
            full = runs.get((ds, bb, pc, "full"), {})
            supervised = runs.get((ds, bb, pc, "supervised_only"), {})
            matched = sorted(set(full) & set(supervised))
            if len(matched) >= 2:
                differences = np.array([full[seed] - supervised[seed] for seed in matched])
                deltas.append(float(differences.mean()))
                errs.append(float(differences.std(ddof=1) / np.sqrt(len(differences))))
            else:
                deltas.append(np.nan)
                errs.append(0)
        ax.bar(xs + (i - 1) * width, deltas, width, yerr=errs, capsize=2, label=BACKBONE_LABELS[bb])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{DATASET_LABELS[d]}\nn={pc}" for d, pc in cells], fontsize=8)
    ax.set_ylabel("SSL − supervised (pp)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if output_dir is not None:
        for ext in ["pdf", "png"]:
            fig.savefig(output_dir / f"backbone_comparison.{ext}", bbox_inches="tight", dpi=200)
        print(f"wrote {output_dir}/backbone_comparison.pdf/.png ({len(cells)} cells)")
    else:
        print(f"computed paired backbone deltas for {len(cells)} cells; pass --output-dir to save")
    plt.close(fig)


if __name__ == "__main__":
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
        help="optional output directory; omitted means calculate without saving",
    )
    args = parser.parse_args()
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    runs = collect(args.results_root)
    print(f"{len(runs)} (dataset, backbone, budget, config) groups found")
    budget_sweep(runs, args.output_dir)
    backbone_comparison(runs, args.output_dir)
