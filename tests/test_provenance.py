"""Test content-addressed provenance, model hashing, and run configuration.

The suite uses temporary JSON and synthetic PyTorch state dictionaries. It
checks that serialization is deterministic, exact run identity controls resume,
and path/config boundaries reject values that could corrupt saved results.
"""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from run_experiment import _coerce_override, result_path, validate_config
from ssl_lib.backbones import model_state_sha256
from ssl_lib.configs import DEFAULTS
from ssl_lib.provenance import (
    atomic_json,
    canonical_hash,
    check_resume,
    workflow_context_identity,
)


def test_canonical_hash_is_order_independent_and_rejects_nan() -> None:
    """Require stable object ordering and strict finite-number JSON encoding.

    Returns:
        ``None`` after asserting deterministic fingerprints and NaN rejection.

    Notes:
        The test exercises the JSON canonicalizer without writing or modifying
        any research artifacts.
    """
    assert canonical_hash({"b": 2, "a": 1}) == canonical_hash({"a": 1, "b": 2})
    with pytest.raises(ValueError):
        canonical_hash({"value": float("nan")})


def test_resume_requires_exact_provenance(tmp_path: Path) -> None:
    """Resume only when saved manifest identity exactly matches the request.

    Args:
        tmp_path: Pytest-owned directory for temporary result JSON.

    Returns:
        ``None`` after testing absent, matching, mismatched, and legacy records.

    Notes:
        Temporary files isolate the provenance decisions from committed results.
    """
    path = tmp_path / "run.json"
    manifest = {"seed": 42, "config": {"lr": 0.001}}
    assert check_resume(path, manifest) is False
    result = {"provenance": {"manifest": manifest, "sha256": canonical_hash(manifest)}}
    atomic_json(path, result)
    assert check_resume(path, manifest) is True
    with pytest.raises(ValueError, match="different provenance"):
        check_resume(path, {"seed": 42, "config": {"lr": 0.002}})

    path.write_text(json.dumps({"test_acc": 50.0}))
    with pytest.raises(ValueError, match="Historical result"):
        check_resume(path, manifest)


def test_workflow_context_requires_full_lowercase_revisions() -> None:
    """Bind workflow provenance only to complete immutable Git revisions.

    Returns:
        ``None`` after accepting valid SHAs and rejecting ambiguous revisions.

    Notes:
        Full lowercase hashes make workflow and implementation identity
        machine-checkable instead of relying on mutable branch labels.
    """
    context = workflow_context_identity("a" * 40, "b" * 40)
    assert context == {
        "parent_repository_revision": "a" * 40,
        "implementation_repository_revision": "b" * 40,
    }
    with pytest.raises(ValueError, match="parent revision"):
        workflow_context_identity("main", "b" * 40)
    with pytest.raises(ValueError, match="implementation revision"):
        workflow_context_identity("a" * 40, "B" * 40)


def test_model_state_fingerprint_changes_with_weights() -> None:
    """Ensure model state fingerprints are stable and weight-sensitive.

    Returns:
        ``None`` after equal weights produce equal hashes and mutation changes one.

    Notes:
        A small in-memory linear layer avoids any checkpoint download or training.
    """
    first = torch.nn.Linear(2, 2)
    second = torch.nn.Linear(2, 2)
    second.load_state_dict(first.state_dict())
    assert model_state_sha256(first) == model_state_sha256(second)
    with torch.no_grad():
        second.weight[0, 0].add_(1)
    assert model_state_sha256(first) != model_state_sha256(second)


def test_model_state_fingerprint_preserves_legacy_nonscalar_digest() -> None:
    """Keep byte-for-byte model hashes stable for formerly supported tensors.

    Returns:
        ``None`` after a fixed two-dimensional weight state matches its saved
        pre-fix SHA-256 fingerprint.

    Notes:
        The historical byte view already worked for tensors with at least one
        dimension. This golden digest ensures adding scalar support does not
        invalidate existing cache provenance for those model states.
    """
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32))
        model.bias.copy_(torch.tensor([0.5, -0.5], dtype=torch.float32))

    assert (
        model_state_sha256(model)
        == "6aa15cf721a729d88961460f13cdff25d532d2bf4dbda271efe049bc9bfac8ff"
    )


def test_model_state_fingerprint_supports_scalar_empty_and_noncontiguous_tensors() -> None:
    """Hash scalar, empty, transposed, and mixed-dtype state entries safely.

    Returns:
        ``None`` after confirming determinism and sensitivity to scalar changes.

    Notes:
        The in-memory provider avoids constructing a large model or downloading
        weights while preserving the state-dictionary interface under test.
    """

    class State:
        """Expose controlled tensor states for byte-hash edge-case checks.

        Notes:
            The state deliberately mixes scalar parameters and buffers, an empty
            tensor, a noncontiguous transpose, and more than one tensor dtype.
        """

        def __init__(self, scalar: float) -> None:
            """Store a scalar parameter value for deterministic hash comparison.

            Args:
                scalar: Float value encoded as one scalar model parameter.

            Notes:
                The buffer, empty array, and transposed tensor remain fixed.
            """
            self.scalar = scalar

        def state_dict(self) -> dict[str, torch.Tensor]:
            """Return the controlled state entries consumed by the hasher.

            Returns:
                Dictionary containing all four synthetic tensor edge cases.

            Notes:
                The transpose is intentionally noncontiguous so hashing must
                normalize memory layout without changing logical tensor shape.
            """
            return {
                "scalar_parameter": torch.tensor(self.scalar, dtype=torch.float32),
                "scalar_buffer": torch.tensor(3, dtype=torch.int64),
                "empty": torch.empty((0,), dtype=torch.float16),
                "noncontiguous": torch.arange(12, dtype=torch.float64).reshape(3, 4).T,
            }

    first = State(1.0)
    same = State(1.0)
    changed = State(2.0)
    first_hash = model_state_sha256(first)
    assert first_hash == model_state_sha256(same)
    assert first_hash != model_state_sha256(changed)


def test_configuration_overrides_are_typed_and_validated() -> None:
    """Reject unknown settings and parse supported CLI scalar types safely.

    Returns:
        ``None`` after checking boolean, numeric, range, and key validation.

    Notes:
        The defaults are copied before mutation, preserving the shared
        scientific configuration used by the experiment runner.
    """
    config = {**DEFAULTS, "feature_dim": 4, "num_classes": 2}
    validate_config(config)
    assert _coerce_override("false", "use_ema") is False
    assert _coerce_override("2.5", "lambda_u") == 2.5
    with pytest.raises(ValueError, match="positive integer"):
        validate_config({**config, "batch_size": 0})
    with pytest.raises(ValueError, match="Unknown configuration keys"):
        validate_config({**config, "typo": 1})


def test_result_tag_cannot_escape_results_tree() -> None:
    """Keep untrusted result tags inside the canonical results directory.

    Returns:
        ``None`` after a path-traversal tag raises its validation error.

    Notes:
        The test only computes a destination path and creates no files.
    """
    with pytest.raises(ValueError, match="path-safe"):
        result_path("cifar10", "dinov2_vitb14", 4, "../../outside", 42)
