"""Run a deterministic CPU training example without external data or weights.

This example sends generated feature rows through the real classifier training
loop. It demonstrates API wiring only; the synthetic score is not a scientific
measurement and must not be compared with a real dataset result.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

# This example is runnable directly from a checkout without installing the
# source tree as a package; keep the existing `code/ssl_lib` layout unchanged.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from run_experiment import validate_config
from ssl_lib.configs import DEFAULTS
from ssl_lib.train import run_single
from ssl_lib.types import FloatArray, IntArray


def synthetic_features(seed: int, rows: int, width: int) -> FloatArray:
    """Generate a deterministic, low-dimensional float32 feature matrix.

    Args:
        seed: Non-negative seed controlling feature values.
        rows: Number of synthetic examples to generate.
        width: Feature dimension used by the classifier.

    Returns:
        Matrix shaped ``[rows, width]`` with float32 elements.

    Raises:
        ValueError: If the seed, row count, or feature width is invalid.

    Notes:
        Values are arbitrary standard-normal samples; they have no relation to
        images, pretrained embeddings, or a real experiment's distribution.
    """
    if seed < 0 or rows < 1 or width < 1:
        raise ValueError("seed must be non-negative and rows/width must be positive")
    rng = np.random.default_rng(seed)
    values: NDArray[np.float32] = rng.normal(size=(rows, width)).astype(np.float32)
    return values


def run_example() -> float:
    """Train a short supervised-only head and return its synthetic score.

    Returns:
        Accuracy percentage on generated held-out feature rows.

    Raises:
        OSError: If the real training loop cannot create temporary outputs.
        ValueError: If the sample/configuration dimensions are inconsistent.

    Notes:
        The seed and generated arrays are deterministic. Temporary checkpoints
        and the training log are removed automatically when the function exits.
    """
    seed = 17
    width = 8
    features = synthetic_features(seed, rows=24, width=width)
    labels: IntArray = np.asarray([0, 1] * 12, dtype=np.int64)
    config_values: dict[str, object] = {
        **DEFAULTS,
        "epochs": 2,
        "eval_every": 1,
        "batch_size": 8,
        "feature_dim": width,
        "num_classes": 2,
        "lambda_u": 0.0,
    }
    config = validate_config(config_values)
    X_lab: FloatArray = features[:12]
    y_lab: IntArray = labels[:12]
    X_val: FloatArray = features[12:18]
    y_val: IntArray = labels[12:18]
    X_test: FloatArray = features[18:]
    y_test: IntArray = labels[18:]

    with tempfile.TemporaryDirectory(prefix="fvs-synthetic-") as temporary:
        result = run_single(
            config,
            seed,
            X_lab,
            y_lab,
            None,
            X_val,
            y_val,
            X_test,
            y_test,
            torch.device("cpu"),
            out_dir=Path(temporary),
            tag="synthetic",
            class_names=["class-0", "class-1"],
            verbose=False,
        )
    return float(result["test_acc"])


def main() -> None:
    """Run the example once and print an explicitly synthetic metric.

    Returns:
        ``None`` after printing the generated-data training outcome.

    Notes:
        The output is a smoke-test signal only and is not a reproducible
        benchmark of model quality.
    """
    accuracy = run_example()
    print(f"Synthetic smoke-test accuracy: {accuracy:.2f}% (not a research result)")


if __name__ == "__main__":
    main()
