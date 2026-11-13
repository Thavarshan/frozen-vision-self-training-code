"""Typed adapter for the optional OpenCLIP model-construction API.

OpenCLIP is an optional third-party dependency and its runtime package does not
provide the complete static contract used here. This module narrows its model
factory to the small constructor interface needed by the backbone registry.
"""

from __future__ import annotations

from importlib import import_module
from typing import Protocol, cast

from torch import nn


class OpenClipApi(Protocol):
    """Model factory surface required by the repository's CLIP backbone.

    Notes:
        The two transform objects returned by the library are unused because
        the project applies its own canonical 224-pixel transform.
    """

    def create_model_and_transforms(
        self,
        model_name: str,
        pretrained: str,
    ) -> tuple[nn.Module, object, object]:
        """Create a model and the package's default preprocessing transforms.

        Args:
            model_name: OpenCLIP architecture identifier.
            pretrained: Approved checkpoint name.

        Returns:
            Model module and two library transform values, which this pipeline
            deliberately ignores in favor of its shared preprocessing contract.

        Notes:
            The approved backbone uses ``ViT-B-16`` with the OpenAI weights to
            match the registered model manifest.
        """


def load_open_clip() -> OpenClipApi:
    """Import OpenCLIP and expose only its registered model constructor.

    Returns:
        Typed module interface for constructing the CLIP model.

    Raises:
        ImportError: If the optional OpenCLIP package is not installed.

    Notes:
        Dynamic import and the documented cast stay localized here so the rest
        of the model pipeline does not inherit an untyped third-party surface.
    """
    module = import_module("open_clip")
    # This cast documents the exact factory surface consumed from open_clip.
    return cast(OpenClipApi, module)
