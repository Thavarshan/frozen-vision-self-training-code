#!/usr/bin/env python3
"""Validate and stage newly trained seed-extension result records.

This helper keeps workflow inputs and saved JSON untrusted until their values
have been checked against the requested run identity and provenance manifest.
It deliberately copies only suffixed run files into a clean artifact folder.
"""

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import TypedDict, cast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssl_lib.provenance import canonical_hash  # noqa: E402
from ssl_lib.types import BackboneName, ConfigName, DatasetName


class Request(TypedDict):
    """Record the requested run identity used to validate staged artifacts.

    Notes:
        Values originate in an explicitly dispatched workflow. Dataset,
        backbone, config, budget, suffix, and seed are validated before this
        record is compared with result JSON and its provenance manifest.
    """

    dataset: DatasetName
    backbone: BackboneName
    labels_per_class: int
    base_config: ConfigName
    tag: str
    seed: int


SUFFIX_PATTERN: re.Pattern[str] = re.compile(r"^[a-z0-9][a-z0-9-]{0,15}$")
DATASETS: set[DatasetName] = {"cifar10", "cifar100", "eurosat", "cub200"}
BACKBONES: set[BackboneName] = {"dinov2_vitb14", "dino_vitb16", "clip_vitb16"}
CONFIGS: set[ConfigName] = {
    "full",
    "supervised_only",
    "fixed_threshold",
    "no_ema",
    "no_calibration",
    "linear_probe",
    "ema_only",
}


def _expected_identity(request: Request) -> dict[str, object]:
    """Expose a typed run identity as a normal mapping for runtime validation.

    Args:
        request: Checked identity assembled from workflow inputs.

    Returns:
        Plain dictionary with all identity fields.

    Notes:
        TypedDict lookups require literal keys; converting here keeps validation
        concise while retaining precise types at the caller boundary.
    """
    return {
        "dataset": request["dataset"],
        "backbone": request["backbone"],
        "labels_per_class": request["labels_per_class"],
        "base_config": request["base_config"],
        "tag": request["tag"],
        "seed": request["seed"],
    }


def suffixed_tag(config: str, suffix: str) -> str:
    """Build a unique path-safe tag from a base configuration and run suffix.

    Args:
        config: A registered experiment configuration name.
        suffix: Lowercase letters, digits, and hyphens, at most 16 chars.

    Returns:
        A result tag compatible with the experiment runner's path rules.

    Raises:
        ValueError: If either part is invalid or the combined tag is too long.

    Notes:
        The suffix separates reruns from historical canonical results and is
        included in the provenance manifest used to validate the artifact.
    """
    if config not in CONFIGS:
        raise ValueError(f"unknown configuration: {config!r}")
    if not SUFFIX_PATTERN.fullmatch(suffix):
        raise ValueError("run suffix must match [a-z0-9][a-z0-9-]{0,15}")
    tag = f"{config}_{suffix}"
    if len(tag) > 64:
        raise ValueError("combined result tag exceeds 64 characters")
    return tag


def _validated_record(path: Path, request: Request) -> dict[str, object]:
    """Load one result and verify its metadata and content-addressed provenance.

    Args:
        path: Expected canonical result path for one dataset/backbone/budget.
        request: Exact run identity expected in both result and manifest.

    Returns:
        The validated JSON object as a string-keyed mapping.

    Raises:
        ValueError: For missing, malformed, mismatched, or unprovenanced data.

    Notes:
        JSON parsing returns dynamically typed values, so field checks happen
        before any identity field is used to stage the result artifact.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or non-regular result file: {path}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid result JSON {path}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"result must be a JSON object: {path}")
    expected = _expected_identity(request)
    for field, expected_value in expected.items():
        actual = record.get(field)
        if type(actual) is not type(expected_value) or actual != expected_value:
            raise ValueError(f"result field {field!r} does not match requested run: {path}")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"result lacks provenance: {path}")
    manifest = provenance.get("manifest")
    fingerprint = provenance.get("sha256")
    if not isinstance(manifest, dict) or not isinstance(fingerprint, str):
        raise ValueError(f"result has malformed provenance: {path}")
    if fingerprint != canonical_hash(manifest):
        raise ValueError(f"result provenance fingerprint is invalid: {path}")
    if any(manifest.get(field) != value for field, value in expected.items()):
        raise ValueError(f"provenance manifest differs from requested run: {path}")
    return cast(dict[str, object], record)


def stage_results(
    results_dir: Path,
    output_dir: Path,
    *,
    dataset: DatasetName,
    backbone: BackboneName,
    budget: int,
    config: ConfigName,
    suffix: str,
    seeds: list[int],
) -> int:
    """Validate each requested suffixed run and copy it into an artifact folder.

    Args:
        results_dir: Directory holding the runner's result files.
        output_dir: Clean destination directory for uploadable JSON files.
        dataset: Registered dataset identifier.
        backbone: Registered frozen-feature backbone identifier.
        budget: Positive labels-per-class budget.
        config: Registered base training configuration.
        suffix: Unique validated suffix appended to the config name.
        seeds: Distinct non-negative seeds requested for this workflow job.

    Returns:
        Number of result JSON files staged.

    Raises:
        ValueError: If request identifiers or any result record are invalid.
        FileExistsError: If a destination file would be overwritten.

    Notes:
        The workflow runner may resume a prior suffixed result only after its
        exact provenance matches. Historical canonical records are never read.
    """
    tag = suffixed_tag(config, suffix)
    return stage_tagged_results(
        results_dir,
        output_dir,
        dataset=dataset,
        backbone=backbone,
        budget=budget,
        config=config,
        tag=tag,
        seeds=seeds,
    )


def stage_tagged_results(
    results_dir: Path,
    output_dir: Path,
    *,
    dataset: DatasetName,
    backbone: BackboneName,
    budget: int,
    config: ConfigName,
    tag: str,
    seeds: list[int],
) -> int:
    """Validate provenance and stage result files for an exact run tag.

    Args:
        results_dir: Directory holding the runner's result files.
        output_dir: Clean destination directory for uploadable JSON files.
        dataset: Registered dataset identifier.
        backbone: Registered frozen-feature backbone.
        budget: Positive labels-per-class budget.
        config: Registered base training configuration.
        tag: Canonical or suffixed tag expected in result paths and manifests.
        seeds: Distinct non-negative seeds requested for this workflow job.

    Returns:
        Number of result JSON files staged.

    Raises:
        ValueError: If request identifiers or any result record are invalid.
        FileExistsError: If a destination file would be overwritten.
        OSError: If the output directory or any artifact cannot be copied.

    Notes:
        The tag must equal the base config or begin with ``<config>_``. Every
        source record and its content-addressed provenance manifest must match
        this exact tag before copying; historical canonical records therefore
        cannot satisfy a request for a suffixed seed extension.
    """
    if dataset not in DATASETS or backbone not in BACKBONES:
        raise ValueError("unknown dataset or backbone")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer")
    if config not in CONFIGS:
        raise ValueError(f"unknown configuration: {config!r}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", tag):
        raise ValueError("tag must contain 1-64 letters, digits, dots, underscores, or hyphens")
    if tag != config and not tag.startswith(f"{config}_"):
        raise ValueError("tag must equal the base config or start with '<config>_'")
    if not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds
    ):
        raise ValueError("seeds must be a non-empty list of non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    output_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        request: Request = {
            "dataset": dataset,
            "backbone": backbone,
            "labels_per_class": budget,
            "base_config": config,
            "tag": tag,
            "seed": seed,
        }
        source = results_dir / f"{tag}_s{seed}.json"
        record = _validated_record(source, request)
        accuracy = record.get("test_acc")
        if (
            isinstance(accuracy, bool)
            or not isinstance(accuracy, (int, float))
            or not math.isfinite(accuracy)
            or not 0 <= accuracy <= 100
        ):
            raise ValueError(f"result test accuracy is missing or invalid: {source}")
        destination = output_dir / source.name
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"refusing to overwrite staged artifact: {destination}")
        shutil.copy2(source, destination)
    return len(seeds)


def main(argv: list[str] | None = None) -> int:
    """Parse the manual-workflow request, validate its records, and stage them.

    Args:
        argv: Optional command-line arguments for tests; defaults to process args.

    Returns:
        Zero after every requested record has been staged.

    Raises:
        SystemExit: Through argparse for malformed or incomplete CLI options.

    Notes:
        Workflow inputs enter through CLI arguments and are validated by the
        same function used by synthetic artifact tests.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--config", choices=sorted(CONFIGS), required=True)
    tag_group = parser.add_mutually_exclusive_group(required=True)
    tag_group.add_argument("--run-suffix")
    tag_group.add_argument("--tag")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    # argparse choices constrain these strings to the same registries used by
    # the typed API; the runtime stage_results validator checks them again.
    dataset = cast(DatasetName, args.dataset)
    backbone = cast(BackboneName, args.backbone)
    config = cast(ConfigName, args.config)
    try:
        if args.run_suffix is not None:
            count = stage_results(
                args.results_dir,
                args.output_dir,
                dataset=dataset,
                backbone=backbone,
                budget=args.budget,
                config=config,
                suffix=args.run_suffix,
                seeds=args.seeds,
            )
        else:
            count = stage_tagged_results(
                args.results_dir,
                args.output_dir,
                dataset=dataset,
                backbone=backbone,
                budget=args.budget,
                config=config,
                tag=args.tag,
                seeds=args.seeds,
            )
    except (FileExistsError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"validated and staged {count} provenance-verified seed-extension results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
