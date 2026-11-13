"""Test EMA state updates and checkpoint-selection safety on synthetic inputs.

Tests instantiate a tiny CPU classifier and synthetic feature matrices. They
never load an image dataset, request pretrained weights, or run an experiment
tier.
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from ssl_lib.configs import DEFAULTS
from ssl_lib.train import ClassifierMLP, run_single, update_ema
from ssl_lib.types import TrainingConfig


def test_ema_updates_parameters_and_batchnorm_buffers() -> None:
    """Blend teacher parameters and copy student batch-normalization buffers.

    Returns:
        ``None`` after checking EMA weights and exact running-state updates.

    Raises:
        AssertionError: If the synthetic model lacks BatchNorm or the teacher
            state does not match the expected EMA/copy values.

    Notes:
        The BatchNorm counter is an integer buffer and must be copied directly;
        floating parameters and buffers follow the EMA update rule.
    """
    student = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    teacher = copy.deepcopy(student)
    with torch.no_grad():
        for parameter in student.parameters():
            parameter.add_(2.0)
        batch_norm = student[1]
        if not isinstance(batch_norm, torch.nn.BatchNorm1d):
            raise AssertionError("synthetic sequential model lost its BatchNorm layer")
        batch_norm.running_mean = torch.tensor([4.0, 4.0])
        batch_norm.num_batches_tracked = torch.tensor(7, dtype=torch.int64)

    old_parameters = [parameter.detach().clone() for parameter in teacher.parameters()]
    update_ema(teacher, student, 0.75)

    for old, current, actual in zip(old_parameters, student.parameters(), teacher.parameters()):
        torch.testing.assert_close(actual, old * 0.75 + current * 0.25)
    torch.testing.assert_close(teacher[1].running_mean, torch.ones(2))
    assert teacher[1].num_batches_tracked == 7


def test_no_validation_run_does_not_load_stale_selected_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Avoid loading a prior selected-model checkpoint when selection is disabled.

    Args:
        tmp_path: Temporary output root for a synthetic one-epoch run.
        monkeypatch: Fixture replacing the global Torch checkpoint loader.

    Returns:
        ``None`` after the test run completes without invoking the forbidden load.

    Notes:
        The saved checkpoint is deliberately stale. Synthetic features, a CPU
        device, and one supervised-only epoch avoid all downloads and datasets.
    """
    cfg: TrainingConfig = {
        **DEFAULTS,
        "feature_dim": 4,
        "num_classes": 2,
        "epochs": 1,
        "batch_size": 4,
        "min_steps_per_epoch": 1,
        "lambda_u": 0.0,
        "no_val_selection": True,
    }
    rng = np.random.RandomState(1)
    features = rng.randn(8, 4).astype(np.float32)
    labels = np.array([0, 1] * 4)
    checkpoint = tmp_path / "checkpoints" / "best_model_smoke_s42.pth"
    checkpoint.parent.mkdir()
    torch.save(ClassifierMLP(4, 2).state_dict(), checkpoint)

    def forbid_load(*_args: object, **_kwargs: object) -> None:
        """Fail immediately if the stale checkpoint path is touched.

        Args:
            *_args: Positional values sent to the checkpoint loader.
            **_kwargs: Keyword values sent to the checkpoint loader.

        Notes:
            The callback replaces ``torch.load`` for only this test scope.
        """
        pytest.fail("a no-validation run must not load a stale selected checkpoint")

    monkeypatch.setattr(torch, "load", forbid_load)
    result = run_single(
        cfg,
        42,
        features,
        labels,
        None,
        features,
        labels,
        features,
        labels,
        torch.device("cpu"),
        tmp_path,
        tag="smoke",
        verbose=False,
    )

    assert np.isfinite(result["test_acc"])
