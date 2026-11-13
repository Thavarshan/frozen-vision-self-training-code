#!/usr/bin/env python3
"""Feature-space analysis per (dataset, backbone) on cached features.

For each cached feature set reports:
- 20-NN cosine accuracy (train features as index, test as queries)
- logistic-regression linear probe accuracy (full labeled train set)
- PCA effective rank (exp of eigenvalue entropy) and variance@50 components
- mean |off-diagonal| feature correlation (redundancy)

Outputs results/feature_analysis.json and results/feature_analysis.tex.

Usage: python code/analyze_features.py
"""

import argparse
import sys
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_stats import BACKBONE_LABELS, DATASET_LABELS  # noqa: E402
from ssl_lib.backbones import BACKBONES  # noqa: E402
from ssl_lib.extract import DATASETS, FEATURES_ROOT, load_features  # noqa: E402
from ssl_lib.provenance import atomic_json  # noqa: E402
from ssl_lib.types import BackboneName, DatasetName, FeatureAnalysis, FloatArray  # noqa: E402

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_ROOT: Path = PROJECT_ROOT / "results"


def effective_rank(X: FloatArray) -> tuple[float, NDArray[np.float64]]:
    """Estimate representation rank using normalized PCA spectral entropy.

    Args:
        X: Finite feature matrix shaped ``[sample, feature]``.

    Returns:
        Exponential entropy rank estimate and PCA eigenvalue proxy vector.

    Raises:
        ValueError: If the matrix is empty, non-finite, or not two-dimensional.

    Notes:
        Singular values are squared to obtain covariance eigenvalue weights.
        This follows Roy and Vetterli's effective-rank definition; a constant
        feature matrix returns zero rank and its all-zero spectrum.
    """
    if X.ndim != 2 or len(X) == 0 or not np.isfinite(X).all():
        raise ValueError("effective_rank requires a non-empty finite feature matrix")
    Xc = X - X.mean(axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    ev = cast(NDArray[np.float64], s**2)
    if ev.sum() == 0:
        return 0.0, ev
    p = ev / ev.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum())), ev


def analyze(
    dataset: DatasetName, backbone: BackboneName, allow_legacy_cache: bool = False
) -> FeatureAnalysis:
    """Calculate cache-based nearest-neighbor, linear, and spectral diagnostics.

    Args:
        dataset: Registered dataset associated with the local feature cache.
        backbone: Registered frozen encoder that produced the features.
        allow_legacy_cache: Explicitly accept a structurally valid old cache.

    Returns:
        Accuracy, effective-rank, 50-component variance, and redundancy
        measurements for this dataset/backbone pair.

    Raises:
        ValueError: If the feature cache or matrix is invalid.
        OSError: If cache files cannot be read.

    Notes:
        The 20-NN metric uses cosine distance after row normalization. The
        linear probe is fit on the complete cached training split, while the
        correlation sample is deterministically selected with seed zero.
    """
    f = load_features(dataset, backbone, allow_legacy=allow_legacy_cache)
    X_tr, y_tr = f["X_train"], f["y_train"]
    X_te, y_te = f["X_test"], f["y_test"]

    knn = KNeighborsClassifier(n_neighbors=20, metric="cosine")
    knn.fit(normalize(X_tr), y_tr)
    knn_acc = 100.0 * knn.score(normalize(X_te), y_te)

    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(X_tr, y_tr)
    lin_acc = 100.0 * lr.score(X_te, y_te)

    erank, ev = effective_rank(X_tr)
    var50 = float(ev[:50].sum() / ev.sum() * 100)

    # feature redundancy: mean |off-diagonal| Pearson correlation
    sub = X_tr[np.random.RandomState(0).choice(len(X_tr), min(10000, len(X_tr)), replace=False)]
    # NumPy's correlation routine does not retain an explicit 2-D shape in its
    # public stub; this runtime result is square by construction from ``sub``.
    corr = cast(NDArray[np.float64], np.corrcoef(sub, rowvar=False))
    off = np.abs(corr[~np.eye(corr.shape[0], dtype=bool)])
    finite = off[np.isfinite(off)]
    mean_corr = float(finite.mean()) if finite.size else None

    return dict(
        dataset=dataset,
        backbone=backbone,
        feature_dim=int(X_tr.shape[1]),
        knn20_acc=float(knn_acc),
        linear_probe_acc=float(lin_acc),
        effective_rank=erank,
        var_at_50pc=var50,
        mean_abs_offdiag_corr=mean_corr,
    )


def main() -> None:
    """Inspect every present feature cache and optionally write reports.

    Returns:
        ``None`` after printing diagnostics and optionally writing JSON/LaTeX.

    Raises:
        SystemExit: Through argparse if the feature-cache root is absent.
        ValueError: If any selected cache or classifier input is invalid.

    Notes:
        Dataset and encoder directory names are checked against the registries
        before indexing display labels or invoking the analysis routine.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-legacy-cache",
        action="store_true",
        help="explicitly accept feature caches without integrity provenance",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="optional destination; omitted means read-only",
    )
    args = parser.parse_args()
    rows: list[FeatureAnalysis] = []
    tex_rows: list[str] = []
    if not FEATURES_ROOT.is_dir():
        parser.error(f"feature cache directory not found: {FEATURES_ROOT}")
    for ds_dir in sorted(FEATURES_ROOT.iterdir()):
        if not ds_dir.is_dir():
            continue
        for bb_dir in sorted(ds_dir.iterdir()):
            if not (bb_dir / "train.npz").exists():
                continue
            raw_dataset, raw_backbone = ds_dir.name, bb_dir.name
            if raw_dataset not in DATASETS or raw_backbone not in BACKBONES:
                parser.error(f"unknown feature-cache directory: {raw_dataset}/{raw_backbone}")
            dataset: DatasetName = raw_dataset
            backbone: BackboneName = raw_backbone
            print(f"Analyzing {dataset}/{backbone} ...")
            r = analyze(dataset, backbone, allow_legacy_cache=args.allow_legacy_cache)
            rows.append(r)
            tex_rows.append(
                f"{DATASET_LABELS[dataset]} & {BACKBONE_LABELS[backbone]} & "
                f"{r['knn20_acc']:.2f} & {r['linear_probe_acc']:.2f} & "
                f"{r['effective_rank']:.0f} & {r['var_at_50pc']:.0f}\\% & "
                f"{r['mean_abs_offdiag_corr']:.3f} \\\\"
            )
            correlation = r["mean_abs_offdiag_corr"]
            print(
                f"  kNN20 {r['knn20_acc']:.2f}%  linear {r['linear_probe_acc']:.2f}%  "
                f"erank {r['effective_rank']:.0f}  var@50 {r['var_at_50pc']:.0f}%  "
                f"corr {correlation if correlation is not None else 'undefined'}"
            )

    if args.output_dir is None:
        print(f"\nCalculated {len(rows)} feature rows (read-only; no files written).")
    else:
        atomic_json(args.output_dir / "feature_analysis.json", rows)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "feature_analysis.tex").write_text("\n".join(tex_rows) + "\n")
        print(f"\nWrote {len(rows)} feature rows to {args.output_dir}")


if __name__ == "__main__":
    main()
