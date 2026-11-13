"""Exercise a tiny synthetic run and safe-resume path through the experiment runner.

All feature arrays, splits, and cache metadata are mocked. The one-epoch run uses
the CPU and never invokes dataset extraction or a pretrained encoder download.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import run_experiment
from ssl_lib.provenance import source_identity
from ssl_lib.types import BackboneName, DatasetName, FeatureBatch, IntArray


def test_synthetic_experiment_records_provenance_and_resumes_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Train one synthetic epoch, persist provenance, then resume without training.

    Args:
        tmp_path: Temporary result root used by the experiment runner.
        monkeypatch: Fixture replacing feature, split, and result-root sources.

    Returns:
        ``None`` after checking the saved identity and no-op matching resume.

    Notes:
        Eight train and four test feature vectors are synthetic. The validation
        indices are fixed, and the classifier runs one CPU epoch with no data or
        checkpoint downloads.
    """
    rng = np.random.RandomState(7)
    features: FeatureBatch = {
        "X_train": rng.normal(size=(8, 768)).astype(np.float32),
        "y_train": np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
        "X_test": rng.normal(size=(4, 768)).astype(np.float32),
        "y_test": np.array([0, 0, 1, 1], dtype=np.int64),
        "class_names": ["class0", "class1"],
        "feature_dim": 768,
        "cache_provenance": {
            "fingerprint": "b" * 64,
            "legacy": False,
            "meta": {},
        },
    }

    def synthetic_features(
        _dataset: DatasetName, _backbone: BackboneName, _allow_legacy: bool = False
    ) -> FeatureBatch:
        """Return the same synthetic feature record for every requested key.

        Args:
            _dataset: Registered dataset key accepted by the mocked loader.
            _backbone: Registered encoder key accepted by the mocked loader.
            _allow_legacy: Legacy-cache switch ignored for this synthetic record.

        Returns:
            Shared two-class feature batch allocated in this test.

        Notes:
            Returning the same arrays makes the first run and resume manifest
            deterministic without touching the actual cache implementation.
        """
        return features

    def synthetic_split(_dataset: DatasetName, _labels: IntArray) -> tuple[IntArray, IntArray]:
        """Return a deterministic two-example validation/test partition.

        Args:
            _dataset: Registered dataset identifier accepted by the splitter.
            _labels: Synthetic labels whose length is four.

        Returns:
            Validation indices ``[0, 2]`` and complementary test indices.

        Notes:
            The selected entries preserve one example from each class.
        """
        return np.array([0, 2], dtype=np.int64), np.array([1, 3], dtype=np.int64)

    monkeypatch.setattr(run_experiment, "_features", synthetic_features)
    monkeypatch.setattr(run_experiment, "val_test_split", synthetic_split)
    monkeypatch.setattr(run_experiment, "RESULTS_ROOT", tmp_path / "results")

    run_experiment.run_cell(
        "cifar10",
        "dinov2_vitb14",
        1,
        "full",
        [42],
        torch.device("cpu"),
        verbose=False,
        extra_overrides={
            "epochs": 1,
            "batch_size": 4,
            "unlabeled_batch_size": 4,
            "min_steps_per_epoch": 1,
            "eval_every": 1,
            "threshold_start": 0.0,
            "threshold_end": 0.0,
            "no_val_selection": True,
        },
        tag="synthetic-smoke",
        orchestrator_revision="a" * 40,
    )

    result_path = tmp_path / "results/cifar10/dinov2_vitb14/n1/synthetic-smoke_s42.json"
    assert result_path.is_file()
    import json

    result = json.loads(result_path.read_text())
    assert np.isfinite(result["test_acc"])
    assert result["provenance"]["manifest"]["seed"] == 42
    assert result["provenance"]["manifest"]["labeled_indices_sha256"]
    assert result["provenance"]["manifest"]["workflow_context"] == {
        "parent_repository_revision": "a" * 40,
        "implementation_repository_revision": source_identity()["git_revision"],
    }

    def training_must_not_repeat(*_args: object, **_kwargs: object) -> None:
        """Fail if a matching provenance record triggers another training run.

        Args:
            *_args: Positional values passed to the training callable.
            **_kwargs: Keyword values passed to the training callable.

        Notes:
            The callback replaces training only after the first result exists.
        """
        pytest.fail("matching provenance should allow safe resume without retraining")

    monkeypatch.setattr(run_experiment, "run_single", training_must_not_repeat)
    run_experiment.run_cell(
        "cifar10",
        "dinov2_vitb14",
        1,
        "full",
        [42],
        torch.device("cpu"),
        verbose=False,
        extra_overrides={
            "epochs": 1,
            "batch_size": 4,
            "unlabeled_batch_size": 4,
            "min_steps_per_epoch": 1,
            "eval_every": 1,
            "threshold_start": 0.0,
            "threshold_end": 0.0,
            "no_val_selection": True,
        },
        tag="synthetic-smoke",
        orchestrator_revision="a" * 40,
    )

    with pytest.raises(ValueError, match="different provenance"):
        run_experiment.run_cell(
            "cifar10",
            "dinov2_vitb14",
            1,
            "full",
            [42],
            torch.device("cpu"),
            verbose=False,
            extra_overrides={
                "epochs": 1,
                "batch_size": 4,
                "unlabeled_batch_size": 4,
                "min_steps_per_epoch": 1,
                "eval_every": 1,
                "threshold_start": 0.0,
                "threshold_end": 0.0,
                "no_val_selection": True,
            },
            tag="synthetic-smoke",
            orchestrator_revision="c" * 40,
        )


def test_overrides_require_unique_tag() -> None:
    """Require an explicit unique tag for noncanonical recipe overrides.

    Returns:
        ``None`` after untagged overrides are rejected before feature loading.

    Notes:
        The test stops at request validation and does not start training.
    """
    with pytest.raises(ValueError, match="explicit unique result tag"):
        run_experiment.run_cell(
            "cifar10",
            "dinov2_vitb14",
            4,
            "full",
            [42],
            torch.device("cpu"),
            extra_overrides={"epochs": 1},
        )
