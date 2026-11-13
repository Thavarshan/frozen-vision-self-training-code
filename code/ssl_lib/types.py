"""Shared static types for the frozen-feature experiment pipeline.

These definitions describe the stable names and JSON shapes passed between
dataset loading, feature extraction, training, statistical analysis, and CI.
Runtime validators remain responsible for data read from files or CLI input.

Floating feature arrays use float32 or float64 dtypes, and integer labels and
index arrays use int32 or int64. Feature matrices have ``[sample, feature]``
layout while labels and split indices have ``[sample]`` layout; runtime cache
validation checks the dependent dimensions that static NumPy types cannot encode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image

if TYPE_CHECKING:
    # Postponed tensor annotations let analysis and CI helpers use these shared
    # schemas without installing the training-only PyTorch dependency.
    import torch

DatasetName: TypeAlias = Literal["cifar10", "cifar100", "eurosat", "cub200"]
BackboneName: TypeAlias = Literal["dinov2_vitb14", "dino_vitb16", "clip_vitb16"]
ConfigName: TypeAlias = Literal[
    "full",
    "supervised_only",
    "fixed_threshold",
    "no_ema",
    "no_calibration",
    "linear_probe",
    "ema_only",
]
FloatDType: TypeAlias = np.float32 | np.float64
IntDType: TypeAlias = np.int32 | np.int64
FloatArray: TypeAlias = NDArray[FloatDType]
IntArray: TypeAlias = NDArray[IntDType]


class Normalization(TypedDict):
    """Store per-channel preprocessing statistics for RGB images.

    Notes:
        Both values contain red, green, and blue entries in channel order.
        Standard deviations are positive values used after scaling to [0, 1].
    """

    mean: tuple[float, float, float]
    std: tuple[float, float, float]


class BackboneSpec(TypedDict):
    """Describe the feature width and preprocessing for one image encoder.

    Notes:
        Feature width is the dimension of each extracted image embedding.
    """

    dim: int
    norm: Normalization


class CellSpec(TypedDict):
    """Describe one matrix cell and its explicit seed group.

    Notes:
        Dataset, encoder, label budget, and configuration define one cell;
        seeds define independent paired repetitions of that cell.
    """

    dataset: DatasetName
    backbone: BackboneName
    budget: int
    config: ConfigName
    seeds: list[int]


class ProvenanceManifest(TypedDict, total=False):
    """Store stable run identity and execution inputs beside result JSON.

    Notes:
        The optional schema allows readers to validate older historical
        records while newly executed runs emit the complete current fields.
    """

    schema_version: int
    dataset: DatasetName
    backbone: BackboneName
    labels_per_class: int
    base_config: ConfigName
    tag: str
    seed: int
    effective_config: dict[str, object]
    cache_fingerprint: str
    accepted_legacy_cache: bool
    validation_indices_sha256: str
    test_indices_sha256: str
    labeled_indices_sha256: str
    unlabeled_indices_sha256: str
    source: dict[str, object]
    environment: dict[str, object]
    workflow_context: WorkflowContext


class WorkflowContext(TypedDict):
    """Identify the exact research workflow and implementation revisions.

    Notes:
        The parent revision identifies the private workflow that initiated an
        operation. The implementation revision identifies the pinned source
        checkout that produced its cache or training result.
    """

    parent_repository_revision: str
    implementation_repository_revision: str


class ProvenanceRecord(TypedDict):
    """Bind one provenance manifest to its canonical JSON digest.

    Notes:
        The SHA-256 value is calculated from canonicalized manifest content so
        resume checks can detect modified execution metadata.
    """

    sha256: str
    manifest: ProvenanceManifest


class ExperimentResult(TypedDict, total=False):
    """Describe the JSON-compatible summary of one completed training run.

    Notes:
        Fields preserve the established result schema and metric units; new
        values are additive so existing artifacts remain readable.
    """

    tag: str
    seed: int
    n_labeled: int
    best_val_acc: float
    best_epoch: int
    test_acc: float
    macro_f1: float
    weighted_f1: float
    avg_epoch_time: float
    total_time_min: float
    history: list[dict[str, float | int | None]]
    per_class_f1: dict[str, float]
    dataset: DatasetName
    backbone: BackboneName
    labels_per_class: int
    base_config: ConfigName
    config_overrides: dict[str, object]
    provenance: ProvenanceRecord


ClassificationMetricValue: TypeAlias = int | float
ClassificationReportEntry: TypeAlias = (
    ClassificationMetricValue | dict[str, ClassificationMetricValue]
)
ClassificationReport: TypeAlias = dict[str, ClassificationReportEntry]


class TrainingHistoryRow(TypedDict, total=False):
    """Record scalar training diagnostics for one completed epoch.

    Notes:
        Loss is dimensionless cross-entropy, accuracy and pseudo-label share are
        percentages, threshold is a probability, and elapsed time is seconds.
    """

    epoch: int
    loss: float
    train_acc: float
    threshold: float
    pseudo_used: int
    pseudo_total: int
    pseudo_pct: float
    val_acc: float | None
    student_val_acc: float | None
    time: float


class LegacyTrainingResult(TypedDict):
    """Describe output written by the retained standalone CIFAR scripts.

    Notes:
        These records preserve the original standalone artifact schema, which
        includes a sklearn classification report rather than unified provenance.
    """

    tag: str
    seed: int
    best_val_acc: float
    best_epoch: int
    test_acc: float
    avg_epoch_time: float
    total_time_min: float
    history: list[TrainingHistoryRow]
    report: ClassificationReport


class FeatureBatch(TypedDict):
    """Describe one validated pair of train and test feature arrays.

    Notes:
        Feature arrays use ``[sample, feature]`` layout and integer labels use
        ``[sample]`` layout. The runtime cache validator checks these shapes
        because NumPy's static array types cannot express dependent dimensions.
    """

    X_train: FloatArray
    y_train: IntArray
    X_test: FloatArray
    y_test: IntArray
    class_names: list[str]
    feature_dim: int
    cache_provenance: CacheValidation


class DatasetBundle(TypedDict):
    """Describe loaded dataset samples before frozen-feature extraction.

    Notes:
        Each item is either an in-memory image array or a path accepted by the
        image loader. Label arrays are one-dimensional and align positionally
        with their corresponding item lists.
    """

    train_items: list[np.ndarray | str]
    train_labels: IntArray
    test_items: list[np.ndarray | str]
    test_labels: IntArray
    class_names: list[str]


class TrainingConfig(TypedDict, total=False):
    """Describe validated options for one classifier-head training run.

    Notes:
        CLI and JSON values enter as untrusted objects. The runner validates
        every configured value and range before treating the mapping as this
        record; optional keys receive their defaults in the training layer.
    """

    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    lr_min: float
    threshold_start: float
    threshold_end: float
    ema_decay: float
    temperature: float
    label_smoothing: float
    lambda_u: float
    grad_clip_norm: float
    eval_every: int
    min_steps_per_epoch: int
    unlabeled_batch_size: int
    fixed_threshold: float | None
    use_ema: bool
    use_calibration: bool
    linear_probe: bool
    l2_normalize: bool
    no_val_selection: bool
    feature_dim: int
    num_classes: int
    labeled_per_class: int


class ModelProvenance(TypedDict, total=False):
    """Identify the exact loaded model state and its approved descriptor.

    Notes:
        The state hash covers sorted model parameters and buffers. The
        descriptor records the model source and preprocessing contract.
    """

    model_state_sha256: str
    manifest: dict[str, object]
    state_hash_scope: str
    resolved_hub_source_commit: str | None
    libraries: dict[str, str | None]
    shard_extraction_source: dict[str, object]


class CacheValidation(TypedDict):
    """Return validated cache metadata and content identity.

    Notes:
        The metadata remains a JSON-compatible mapping so historical schema
        versions can be read without rewriting their stored representation.
    """

    meta: dict[str, object]
    legacy: bool
    fingerprint: str


class FeatureAnalysis(TypedDict):
    """Summarize derived feature-space diagnostics for one dataset/encoder.

    Notes:
        Accuracies and variance are percentages; effective rank is dimensionless.
        The correlation estimate is unavailable when every off-diagonal entry
        is non-finite, such as a constant feature dimension.
    """

    dataset: DatasetName
    backbone: BackboneName
    feature_dim: int
    knn20_acc: float
    linear_probe_acc: float
    effective_rank: float
    var_at_50pc: float
    mean_abs_offdiag_corr: float | None


class Embedding(Protocol):
    """Callable interface shared by frozen backbone embedding methods.

    Notes:
        The protocol keeps model loading independent of specific hub or
        contrastive-encoder package types.
    """

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        """Map an image batch to a two-dimensional feature tensor.

        Args:
            batch: Image tensor shaped ``[batch, channels, height, width]``.

        Returns:
            Feature tensor shaped ``[batch, feature_dimension]``.

        Notes:
            Implementations run without gradients because backbone weights are
            frozen during cache creation.
        """


class ImageTransform(Protocol):
    """Callable interface for deterministic PIL-to-tensor preprocessing.

    Notes:
        Concrete torchvision transform objects are adapted at the import
        boundary because several supported torchvision releases omit precise
        callable annotations for composed transforms.
    """

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """Convert one PIL image into a normalized image tensor.

        Args:
            image: Three-channel RGB image in the dataset's original format.

        Returns:
            Float tensor shaped ``[channels, height, width]``.

        Notes:
            Implementations resize to the canonical backbone input geometry.
        """


class StateDictProvider(Protocol):
    """Structural interface required by the loaded-model state hasher.

    Notes:
        Synthetic providers implement this one method in tests, allowing byte
        hashing to be verified without downloading pretrained weights.
    """

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return named model parameters and buffers in PyTorch state format.

        Returns:
            Mapping-compatible dictionary containing tensor values.

        Notes:
            Requiring only this method makes hash behavior testable with
            synthetic scalar, empty, and noncontiguous tensors.
        """
