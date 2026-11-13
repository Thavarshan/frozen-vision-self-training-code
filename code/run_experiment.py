#!/usr/bin/env python3
"""Unified experiment runner: any dataset x backbone x budget x config.

Usage:
    # Single cell
    python code/run_experiment.py --dataset cifar10 --backbone dinov2_vitb14 \
        --budget 400 --config full --seeds 42 123 456

    # Whole tier (resumable: skips runs whose result JSON already exists)
    python code/run_experiment.py --tier tier1
    python code/run_experiment.py --tier tier2 --dry-run

    # Feature extraction only
    python code/run_experiment.py --extract cifar10 --backbone dinov2_vitb14

Results land in results/{dataset}/{backbone}/n{per_class}/{config}_s{seed}.json
"""

import argparse
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from ssl_lib import datasets as dataset_module
from ssl_lib.configs import DEFAULTS, get_ablation_configs, tier_cells
from ssl_lib.datasets import budget_split, val_test_split
from ssl_lib.extract import extract_features, load_features
from ssl_lib.provenance import (
    atomic_json,
    canonical_hash,
    check_resume,
    environment_identity,
    source_identity,
)
from ssl_lib.train import run_single
from ssl_lib.types import (
    BackboneName,
    ConfigName,
    DatasetName,
    FeatureBatch,
    ProvenanceManifest,
    TrainingConfig,
)

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_ROOT: Path = PROJECT_ROOT / "results"


def get_device() -> torch.device:
    """Select the best available local accelerator, with CPU fallback.

    Returns:
        Device used for feature extraction or classifier training.

    Notes:
        This preference order is intentionally Metal, CUDA, then CPU to match
        the historical workstation workflow and portable CI execution.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def result_path(
    dataset: DatasetName, backbone: BackboneName, per_class: int, config: str, seed: int
) -> Path:
    """Return the canonical location for one configuration and seed.

    Args:
        dataset: Registered dataset name.
        backbone: Registered frozen encoder name.
        per_class: Positive labelled examples per class.
        config: Path-safe run tag, including optional variant suffix.
        seed: Non-negative NumPy-compatible random seed.

    Returns:
        Result JSON path beneath the repository's ``results/`` directory.

    Raises:
        ValueError: If a dataset, backbone, budget, seed, or tag is invalid.

    Notes:
        The tag is included in the filename so variants cannot overwrite the
        canonical ``full`` or ``supervised_only`` experiment records.
    """
    if dataset not in DATASETS or backbone not in BACKBONES:
        raise ValueError(f"Unknown dataset/backbone: {dataset!r}/{backbone!r}")
    if not isinstance(per_class, int) or isinstance(per_class, bool) or per_class < 1:
        raise ValueError("labels per class must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(config, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", config):
        raise ValueError("result tag must be a path-safe identifier")
    return RESULTS_ROOT / dataset / backbone / f"n{per_class}" / f"{config}_s{seed}.json"


_FEATURE_CACHE: dict[tuple[DatasetName, BackboneName, bool], FeatureBatch] = {}
DATASETS: set[DatasetName] = {"cifar10", "cifar100", "eurosat", "cub200"}
BACKBONES: set[BackboneName] = {"dinov2_vitb14", "dino_vitb16", "clip_vitb16"}
EXTRA_CONFIG_KEYS: set[str] = {
    "fixed_threshold",
    "linear_probe",
    "l2_normalize",
    "no_val_selection",
}
BOOLEAN_CONFIG_KEYS: set[str] = {
    "use_ema",
    "use_calibration",
    "linear_probe",
    "l2_normalize",
    "no_val_selection",
}
INTEGER_CONFIG_KEYS: set[str] = {
    "epochs",
    "batch_size",
    "eval_every",
    "min_steps_per_epoch",
    "unlabeled_batch_size",
    "feature_dim",
    "num_classes",
}
NUMERIC_CONFIG_KEYS: set[str] = {
    "lr",
    "weight_decay",
    "lr_min",
    "threshold_start",
    "threshold_end",
    "ema_decay",
    "temperature",
    "label_smoothing",
    "lambda_u",
    "grad_clip_norm",
    "fixed_threshold",
}


def validate_config(config: Mapping[str, object]) -> TrainingConfig:
    """Validate keys, value types, and mathematical ranges for training.

    Args:
        config: Candidate settings after defaults, ablations, and CLI overrides.

    Returns:
        Same settings narrowed to the validated training-config type.

    Raises:
        ValueError: If keys, scalar types, or numeric ranges are invalid.

    Notes:
        This is the trust boundary for configuration dictionaries. Runtime
        checks precede the cast so downstream training can use typed settings.
    """
    allowed = set(DEFAULTS) | EXTRA_CONFIG_KEYS | {"feature_dim", "num_classes"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    for key in INTEGER_CONFIG_KEYS:
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in BOOLEAN_CONFIG_KEYS & config.keys():
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be true or false")
    for key in NUMERIC_CONFIG_KEYS & config.keys():
        value = config[key]
        if value is None and key == "fixed_threshold":
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{key} must be a finite number")

    def numeric(key: str, default: float) -> float:
        """Return one already-validated numeric setting for range checks.

        Args:
            key: Configuration key to retrieve.
            default: Numeric default used when an optional key is absent.

        Returns:
            Value converted to a float after rejecting booleans and non-numbers.

        Raises:
            ValueError: If a present value is not numeric.

        Notes:
            The outer validator checks every configured numerical key first;
            this helper also validates absent optional defaults before the
            comparisons below so the narrowed value never remains ``object``.
        """
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be numeric")
        return float(value)

    for key in ("lr", "temperature", "grad_clip_norm"):
        if numeric(key, 1.0) <= 0:
            raise ValueError(f"{key} must be greater than zero")
    for key in ("weight_decay", "lr_min", "lambda_u"):
        if numeric(key, 0.0) < 0:
            raise ValueError(f"{key} must be non-negative")
    if numeric("lr_min", 0.0) > numeric("lr", float("inf")):
        raise ValueError("lr_min cannot exceed lr")
    if not 0 <= numeric("ema_decay", 0.0) < 1:
        raise ValueError("ema_decay must be in [0, 1)")
    if not 0 <= numeric("label_smoothing", 0.0) < 1:
        raise ValueError("label_smoothing must be in [0, 1)")
    for key in ("threshold_start", "threshold_end"):
        if not 0 <= numeric(key, 0.0) <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if numeric("threshold_start", 0.0) > numeric("threshold_end", 1.0):
        raise ValueError("threshold_start cannot exceed threshold_end")
    fixed = config.get("fixed_threshold")
    if fixed is not None and (
        isinstance(fixed, bool) or not isinstance(fixed, (int, float)) or not 0 <= fixed <= 1
    ):
        raise ValueError("fixed_threshold must be in [0, 1]")
    return cast(TrainingConfig, config)


def _coerce_override(raw: str, key: str) -> bool | int | float:
    """Parse one CLI ``key=value`` setting according to its declared type.

    Args:
        raw: Text after the first equals sign.
        key: Registered boolean, integer, or numeric setting name.

    Returns:
        Parsed boolean, integer, or floating-point value.

    Raises:
        ValueError: If the key is unsupported or the value is malformed.

    Notes:
        Conversion follows the key registry; strings are never evaluated as
        Python expressions or interpolated into generated code.
    """
    if key in BOOLEAN_CONFIG_KEYS:
        if raw.lower() not in {"true", "false"}:
            raise ValueError(f"{key} must be true or false")
        return raw.lower() == "true"
    if key in INTEGER_CONFIG_KEYS:
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"{key} must be an integer") from exc
    if key in NUMERIC_CONFIG_KEYS:
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"{key} must be a number") from exc
    raise ValueError(f"Unsupported configuration key: {key}")


def _features(
    dataset: DatasetName, backbone: BackboneName, allow_legacy_cache: bool = False
) -> FeatureBatch:
    """Load and memoize at most one validated dataset/backbone cache.

    Args:
        dataset: Dataset cache identifier.
        backbone: Backbone cache identifier.
        allow_legacy_cache: Explicitly permit structurally validated legacy data.

    Returns:
        Training and held-out arrays with class names and cache fingerprint.

    Raises:
        ValueError: If the requested feature cache is absent or invalid.

    Notes:
        A new cache key clears the previous entry so large arrays do not retain
        multiple dataset/backbone pairs in RAM at once.
    """
    key = (dataset, backbone, allow_legacy_cache)
    if key not in _FEATURE_CACHE:
        _FEATURE_CACHE.clear()  # keep at most one dataset x backbone in RAM
        _FEATURE_CACHE[key] = load_features(dataset, backbone, allow_legacy=allow_legacy_cache)
    return _FEATURE_CACHE[key]


def _l2_normalize(X: NDArray[np.floating]) -> NDArray[np.floating]:
    """Normalize each feature row to unit L2 length with a small floor.

    Args:
        X: Two-dimensional matrix with one feature vector per row.

    Returns:
        Row-normalized matrix with the same number of rows and columns.

    Notes:
        The denominator floor avoids division by zero for all-zero embeddings.
    """
    # NumPy's ufunc stubs lose the dtype parameter although this operation
    # preserves the floating input type and two-dimensional matrix shape.
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return cast(NDArray[np.floating], X / norms)


def _display_path(path: Path) -> Path:
    """Render repository paths relative to the project root when possible.

    Args:
        path: Absolute or external path to display in logs.

    Returns:
        Relative path inside the project, or the original path otherwise.

    Notes:
        This changes only log presentation; the returned path is not used to
        redirect or mutate experiment outputs.
    """
    try:
        return Path(path).relative_to(PROJECT_ROOT)
    except ValueError:
        return Path(path)


def run_cell(
    dataset: DatasetName,
    backbone: BackboneName,
    per_class: int,
    config: ConfigName,
    seeds: list[int],
    device: torch.device,
    force: bool = False,
    verbose: bool = True,
    extra_overrides: Mapping[str, object] | None = None,
    tag: str | None = None,
    allow_legacy_cache: bool = False,
    orchestrator_revision: str | None = None,
) -> None:
    """Train requested seeds and atomically write validated result records.

    Args:
        dataset: Registered dataset key.
        backbone: Registered frozen-feature encoder key.
        per_class: Label budget applied independently to each class.
        config: Registered base training recipe.
        seeds: Distinct seeds shared by paired recipe arms.
        device: Torch device for the trainable classifier head.
        force: Rerun an exact-provenance result instead of resuming it.
        verbose: Print training progress when true.
        extra_overrides: Optional typed or CLI-validated recipe adjustments.
        tag: Result tag; defaults to ``config`` for canonical runs.
        allow_legacy_cache: Explicitly permit old cache metadata formats.
        orchestrator_revision: Optional 40-character commit of the research
            repository that dispatched this workflow run.

    Returns:
        ``None`` after every non-resumed seed has been written.

    Raises:
        ValueError: If a cache, run identity, provenance, or config is invalid.

    Notes:
        Labelled and unlabelled indices use the run seed. Both arms share the
        same indices; exact provenance controls safe resume and overwrite.
    """
    if dataset not in DATASETS or backbone not in BACKBONES:
        raise ValueError(f"Unknown dataset/backbone: {dataset!r}/{backbone!r}")
    if not isinstance(per_class, int) or isinstance(per_class, bool) or per_class < 1:
        raise ValueError("labels per class must be a positive integer")
    if not seeds or any(
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds
    ):
        raise ValueError("seeds must be a non-empty list of non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates")
    if orchestrator_revision is not None and not re.fullmatch(
        r"[0-9a-f]{40}", orchestrator_revision
    ):
        raise ValueError("orchestrator revision must be a lowercase 40-character Git commit SHA")
    if config not in get_ablation_configs():
        raise ValueError(f"Unknown base config: {config}")
    if extra_overrides and tag is None:
        raise ValueError("configuration overrides require an explicit unique result tag")
    tag = config if tag is None else tag
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", tag) or tag in {".", ".."}:
        raise ValueError("tag must be a 1–64 character path-safe identifier")
    feats = _features(dataset, backbone, allow_legacy_cache)
    num_classes = len(feats["class_names"])
    val_idx, test_idx = val_test_split(dataset, feats["y_test"])

    overrides = get_ablation_configs()[config]
    candidate_cfg: dict[str, object] = {
        **DEFAULTS,
        **overrides,
        **(extra_overrides or {}),
        "feature_dim": feats["feature_dim"],
        "num_classes": num_classes,
    }
    cfg = validate_config(candidate_cfg)

    X_train, X_test_all = feats["X_train"], feats["X_test"]
    if cfg.get("l2_normalize", False):
        X_train, X_test_all = _l2_normalize(X_train), _l2_normalize(X_test_all)
    X_val, y_val = X_test_all[val_idx], feats["y_test"][val_idx]
    X_test, y_test = X_test_all[test_idx], feats["y_test"][test_idx]

    for seed in seeds:
        rpath = result_path(dataset, backbone, per_class, tag, seed)
        lab_idx, unlab_idx = budget_split(feats["y_train"], per_class, seed)
        X_lab, y_lab = X_train[lab_idx], feats["y_train"][lab_idx]
        X_unlab = X_train[unlab_idx] if cfg.get("lambda_u", 0.0) > 0 else None

        source = source_identity()
        manifest: ProvenanceManifest = {
            "schema_version": 1,
            "dataset": dataset,
            "backbone": backbone,
            "labels_per_class": per_class,
            "base_config": config,
            "tag": tag,
            "seed": seed,
            "effective_config": dict(cfg),
            "cache_fingerprint": feats["cache_provenance"]["fingerprint"],
            "accepted_legacy_cache": feats["cache_provenance"]["legacy"],
            "validation_indices_sha256": canonical_hash(val_idx.tolist()),
            "test_indices_sha256": canonical_hash(test_idx.tolist()),
            "labeled_indices_sha256": canonical_hash(lab_idx.tolist()),
            "unlabeled_indices_sha256": canonical_hash(unlab_idx.tolist()),
            "source": source,
            "environment": environment_identity(torch.__version__, np.__version__, device),
        }
        if orchestrator_revision is not None:
            implementation_revision = source.get("git_revision")
            if not isinstance(implementation_revision, str):
                raise ValueError(
                    "workflow provenance requires a checked-out implementation revision"
                )
            manifest["workflow_context"] = {
                "parent_repository_revision": orchestrator_revision,
                "implementation_repository_revision": implementation_revision,
            }
        if rpath.exists():
            try:
                matching = check_resume(rpath, dict(manifest))
            except ValueError as exc:
                legacy_canonical = (
                    str(exc).startswith("Historical result")
                    and not force
                    and tag == config
                    and not extra_overrides
                )
                if legacy_canonical:
                    print(
                        f"skip preserved historical result (no provenance): {_display_path(rpath)}"
                    )
                    continue
                raise
            if matching and not force:
                print(f"skip (matching provenance): {_display_path(rpath)}")
                continue

        out_dir = rpath.parent
        result = run_single(
            cfg,
            seed,
            X_lab,
            y_lab,
            X_unlab,
            X_val,
            y_val,
            X_test,
            y_test,
            device,
            out_dir=out_dir,
            tag=tag,
            class_names=feats["class_names"],
            verbose=verbose,
        )
        result["dataset"] = dataset
        result["backbone"] = backbone
        result["labels_per_class"] = per_class
        result["base_config"] = config
        result["config_overrides"] = dict(extra_overrides or {})
        result["provenance"] = {
            "sha256": canonical_hash(manifest),
            "manifest": manifest,
        }
        rpath.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(rpath, result)
        print(
            f"{dataset}/{backbone}/n{per_class}/{tag}/s{seed}: "
            f"test={result['test_acc']:.2f}%  "
            f"({result['total_time_min']:.1f} min)"
        )


def main() -> None:
    """Parse the CLI and dispatch extraction, one cell, or a named tier.

    Returns:
        ``None`` after the requested operation completes.

    Raises:
        SystemExit: Through argparse for invalid or incompatible CLI options.

    Notes:
        Only explicit configurations reach training. Dataset downloads and
        pretrained-model fetches occur only after argument validation.
    """
    global RESULTS_ROOT
    p = argparse.ArgumentParser(description="Unified SSL experiment runner")
    p.add_argument("--dataset", choices=sorted(DATASETS))
    p.add_argument("--backbone", choices=sorted(BACKBONES), default="dinov2_vitb14")
    p.add_argument("--budget", type=int, help="labels per class")
    p.add_argument(
        "--config", type=str, default="full", choices=list(get_ablation_configs().keys())
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--tier", type=str, choices=["tier1", "tier2"])
    p.add_argument("--extract", type=str, help="extract features for this dataset and exit")
    p.add_argument(
        "--set",
        dest="overrides",
        type=str,
        nargs="*",
        default=[],
        help="config overrides as key=value (e.g. --set lambda_u=1.0 l2_normalize=true)",
    )
    p.add_argument(
        "--tag",
        type=str,
        default=None,
        help="result-file tag (defaults to --config); use for variant runs so they do not collide",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="rerun only when an existing modern result has matching provenance",
    )
    p.add_argument(
        "--allow-legacy-cache",
        action="store_true",
        help="explicitly accept structurally valid caches without integrity provenance",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--orchestrator-revision",
        type=str,
        default=None,
        help="40-character parent repository commit that dispatched this run",
    )
    p.add_argument(
        "--results-root",
        type=Path,
        default=RESULTS_ROOT,
        help="directory for generated run records and checkpoints",
    )
    p.add_argument(
        "--split-dir",
        type=Path,
        default=RESULTS_ROOT / "splits",
        help="directory containing or receiving deterministic split-index JSON",
    )
    args = p.parse_args()

    if args.orchestrator_revision is not None and not re.fullmatch(
        r"[0-9a-f]{40}", args.orchestrator_revision
    ):
        p.error("--orchestrator-revision must be a lowercase 40-character Git commit SHA")

    # Results and protocol splits can live in a separate consumer checkout while
    # the executable source and feature cache remain rooted in this submodule.
    # Updating these module-level roots before dispatch preserves the existing
    # library API and keeps source fingerprints tied to the implementation.
    RESULTS_ROOT = args.results_root.resolve()
    dataset_module.SPLITS_DIR = args.split_dir.resolve()

    if args.overrides and not args.tag:
        p.error(
            "--set requires a unique explicit --tag so variants cannot overwrite canonical results"
        )
    if args.tier and (args.dataset or args.budget or args.overrides or args.tag):
        p.error("--tier cannot be combined with single-cell options")
    if args.extract and (args.tier or args.dataset or args.budget or args.overrides or args.tag):
        p.error("--extract cannot be combined with training options")
    if args.budget is not None and args.budget < 1:
        p.error("--budget must be positive")
    if args.tag and (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", args.tag) or args.tag in {".", ".."}
    ):
        p.error("--tag must be a 1–64 character path-safe identifier")

    device = get_device()
    print(f"Device: {device}")

    if args.extract:
        dataset = cast(DatasetName, args.extract)
        backbone = cast(BackboneName, args.backbone)
        # argparse choices validate these identifiers before the type narrowing.
        extract_features(dataset, backbone, device, allow_legacy=args.allow_legacy_cache)
        return

    if args.tier:
        cells = list(tier_cells(args.tier))
        n_runs = sum(len(seeds) for *_, seeds in cells)
        print(f"{args.tier}: {len(cells)} cells, {n_runs} runs")
        if args.dry_run:
            for ds, bb, pc, config, seeds in cells:
                done = sum(result_path(ds, bb, pc, config, s).exists() for s in seeds)
                print(
                    f"  {ds:9s} {bb:14s} n{pc:<4d} {config:16s} "
                    f"seeds={seeds}  done={done}/{len(seeds)}"
                )
            return
        prepared_features = set()
        for ds, bb, pc, config, seeds in cells:
            feature_key = (ds, bb)
            if feature_key not in prepared_features:
                # Avoid repeated cache validation and extraction for each cell.
                extract_features(ds, bb, device, allow_legacy=args.allow_legacy_cache)
                prepared_features.add(feature_key)
            run_cell(
                ds,
                bb,
                pc,
                config,
                seeds,
                device,
                force=args.force,
                verbose=not args.quiet,
                allow_legacy_cache=args.allow_legacy_cache,
                orchestrator_revision=args.orchestrator_revision,
            )
        return

    if not (args.dataset and args.budget is not None):
        p.error("need --dataset and --budget (or --tier / --extract)")
    extra = {}
    allowed = set(DEFAULTS) | EXTRA_CONFIG_KEYS
    for item in args.overrides:
        if "=" not in item:
            p.error(f"override must use key=value syntax: {item!r}")
        key, raw = item.split("=", 1)
        if key not in allowed or key in {"feature_dim", "num_classes"}:
            p.error(f"unsupported override key: {key!r}")
        if key in extra:
            p.error(f"duplicate override key: {key!r}")
        try:
            extra[key] = _coerce_override(raw, key)
        except ValueError as exc:
            p.error(str(exc))
    dataset = cast(DatasetName, args.dataset)
    backbone = cast(BackboneName, args.backbone)
    config = cast(ConfigName, args.config)
    # argparse choices constrain these strings to the registered type literals.
    try:
        validate_config(
            {
                **DEFAULTS,
                **get_ablation_configs()[config],
                **extra,
                "feature_dim": 1,
                "num_classes": 1,
            }
        )
    except ValueError as exc:
        p.error(str(exc))

    extract_features(dataset, backbone, device, allow_legacy=args.allow_legacy_cache)
    run_cell(
        dataset,
        backbone,
        args.budget,
        config,
        args.seeds,
        device,
        force=args.force,
        verbose=not args.quiet,
        extra_overrides=extra,
        tag=args.tag,
        allow_legacy_cache=args.allow_legacy_cache,
        orchestrator_revision=args.orchestrator_revision,
    )


if __name__ == "__main__":
    main()
