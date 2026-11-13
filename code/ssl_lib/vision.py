"""Typed boundary for the optional torchvision dataset and transform APIs.

Torchvision does not publish a complete static typing contract for every
supported release. This module isolates that dynamic package import behind
small protocols for the exact constructors and fields used by the pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from typing import Protocol, cast

import numpy as np

from .types import ImageTransform


class TransformStage(Protocol):
    """Callable stage accepted by the configured image transform sequence.

    Notes:
        A torchvision pipeline changes representations between PIL images and
        tensors, so the dynamically imported callable is adapted at the module
        boundary rather than pretending its input/output stays identical.
    """

    def __call__(self, image: object) -> object:
        """Apply one preprocessing step to its current image value.

        Args:
            image: PIL image or tensor produced by an earlier transform stage.

        Returns:
            Updated image representation for the next transform stage.

        Notes:
            Concrete torchvision call signatures vary across transform classes;
            only the composed public transform has a stable typed contract.
        """


class InterpolationMode(Protocol):
    """Expose the bicubic interpolation constant used by preprocessing.

    Notes:
        The constant is passed back to torchvision and its concrete enum type
        remains owned by that library.
    """

    BICUBIC: object


class TransformNamespace(Protocol):
    """Describe torchvision transform factories required by the pipeline.

    Notes:
        This interface intentionally includes only deterministic resize,
        tensor conversion, channel normalization, and composition.
    """

    InterpolationMode: InterpolationMode

    def Compose(self, transforms: Sequence[TransformStage]) -> ImageTransform:
        """Compose preprocessing stages into a PIL-to-tensor transform.

        Args:
            transforms: Ordered deterministic preprocessing operations.

        Returns:
            Callable mapping one RGB PIL image to its normalized tensor.

        Notes:
            The dynamic adapter narrows the composed return type to the
            repository's stable :class:`ImageTransform` protocol.
        """

    def Resize(
        self,
        size: tuple[int, int],
        *,
        interpolation: object | None = None,
        antialias: bool | None = None,
    ) -> TransformStage:
        """Create a deterministic image resize stage.

        Args:
            size: Output height and width in pixels.
            interpolation: Library enum value selecting the resampling kernel.
            antialias: Whether resize applies antialias filtering.

        Returns:
            Callable resize transform accepted by :meth:`Compose`.

        Notes:
            The shared pipeline supplies bicubic antialiased resize settings;
            legacy entrypoints may retain torchvision's historical defaults.
        """

    def ToTensor(self) -> TransformStage:
        """Create the PIL-to-tensor conversion stage.

        Returns:
            Callable conversion transform accepted by :meth:`Compose`.

        Notes:
            Torchvision scales uint8 RGB pixels into floating tensors using its
            standard ``ToTensor`` behavior.
        """

    def Normalize(
        self,
        mean: Sequence[float],
        std: Sequence[float],
    ) -> TransformStage:
        """Create per-channel normalization for RGB tensors.

        Args:
            mean: Red, green, and blue channel means.
            std: Positive red, green, and blue channel standard deviations.

        Returns:
            Callable normalization transform accepted by :meth:`Compose`.

        Notes:
            Values are applied channel-wise after image values have been
            converted from integer pixels into floating-point tensors.
        """


class CifarDataset(Protocol):
    """Fields shared by torchvision's CIFAR-10 and CIFAR-100 datasets.

    Notes:
        Pixel data is sample-major HWC uint8 in supported torchvision
        versions; target and class order align with those image rows.
    """

    data: np.ndarray
    targets: Sequence[int]
    classes: Sequence[str]


class EuroSatDataset(Protocol):
    """Fields consumed from torchvision's EuroSAT image dataset.

    Notes:
        Each sample is a filesystem path and integer category identifier.
    """

    samples: Sequence[tuple[str, int]]
    classes: Sequence[str]


class CifarFactory(Protocol):
    """Typed dataset constructor shared by CIFAR torchvision classes.

    Notes:
        Both classes expose the same fields to the feature pipeline while
        retaining the source-specific image shape and class labels.
    """

    def __call__(self, *, root: str, train: bool, download: bool) -> CifarDataset:
        """Load a CIFAR split or download it when missing.

        Args:
            root: Local dataset cache directory.
            train: Whether to load the training rather than test partition.
            download: Whether the library may fetch absent source files.

        Returns:
            Dataset exposing aligned images, labels, and class names.

        Notes:
            Source downloads are enabled only by explicit caller argument.
        """


class EuroSatFactory(Protocol):
    """Typed constructor for the EuroSAT torchvision dataset.

    Notes:
        The returned sample list contains image paths rather than decoded
        arrays, allowing lazy file loading during feature extraction.
    """

    def __call__(self, *, root: str, download: bool) -> EuroSatDataset:
        """Load EuroSAT samples or download them when missing.

        Args:
            root: Local dataset cache directory.
            download: Whether the library may fetch absent source files.

        Returns:
            Dataset exposing image paths, labels, and class names.

        Notes:
            Source downloads are enabled only by explicit caller argument.
        """


class DatasetNamespace(Protocol):
    """Expose supported torchvision dataset constructors.

    Notes:
        Dataset loading remains optional until the runner requests a dataset.
    """

    CIFAR10: CifarFactory
    CIFAR100: CifarFactory
    EuroSAT: EuroSatFactory


class TorchvisionNamespace(Protocol):
    """Minimal top-level torchvision namespace used by maintained code.

    Notes:
        Dynamic import occurs only when dataset or transform loading is
        requested, so lightweight statistics tools do not require torchvision.
    """

    datasets: DatasetNamespace
    transforms: TransformNamespace


def load_torchvision() -> TorchvisionNamespace:
    """Import torchvision and narrow it to maintained repository interfaces.

    Returns:
        Dataset and transform namespaces described by local protocols.

    Raises:
        ImportError: If torchvision is missing or fails during import.

    Notes:
        The cast is the single dynamic boundary for torchvision's incomplete
        typing metadata. Callers see concrete typed contracts and avoid Any.
    """
    module = import_module("torchvision")
    # This cast localizes torchvision's missing PEP 561 surface and documents
    # the exact runtime members each caller is allowed to use.
    return cast(TorchvisionNamespace, module)
