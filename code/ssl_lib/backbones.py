"""Frozen backbone registry with one canonical preprocessing pipeline.

All backbones share the same geometry — Resize((224,224), bicubic,
antialias) — and differ only in normalization statistics, so cross-backbone
comparisons are not confounded by preprocessing.
"""

import hashlib
import json
import subprocess
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Literal, cast, overload

import torch
from torch import nn

from .clip import load_open_clip
from .types import (
    BackboneName,
    BackboneSpec,
    Embedding,
    ImageTransform,
    ModelProvenance,
    Normalization,
    StateDictProvider,
)
from .vision import load_torchvision

IMAGENET_STATS: Normalization = dict(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
CLIP_STATS: Normalization = dict(
    mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)
)

BACKBONES: dict[BackboneName, BackboneSpec] = {
    "dinov2_vitb14": dict(dim=768, norm=IMAGENET_STATS),
    "dino_vitb16": dict(dim=768, norm=IMAGENET_STATS),
    "clip_vitb16": dict(dim=512, norm=CLIP_STATS),
}

TRANSFORM_DESC: str = "Resize((224,224), bicubic, antialias=True) + ToTensor + Normalize"


def canonical_transform(norm: Normalization) -> ImageTransform:
    """Build the repository-wide deterministic image preprocessing pipeline.

    Args:
        norm: Channel-wise mean and standard-deviation tuples.

    Returns:
        Torchvision transform callable mapping RGB images to normalized tensors.

    Raises:
        ImportError: If torchvision transforms are unavailable.

    Notes:
        Every backbone receives 224 by 224 bicubic images. Only normalization
        statistics vary, so preprocessing geometry does not confound comparisons.
    """
    T = load_torchvision().transforms

    transform = T.Compose(
        [
            T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize(mean=norm["mean"], std=norm["std"]),
        ]
    )
    return transform


def model_state_sha256(model: StateDictProvider) -> str:
    """Hash model parameter and buffer names, shapes, dtypes, and exact bytes.

    Args:
        model: Fully loaded PyTorch model whose state defines cache provenance.

    Returns:
        Lowercase hexadecimal SHA-256 fingerprint.

    Notes:
        Tensor metadata is part of the hash. Flattening before byte reinterpretation
        supports scalar parameters, scalar buffers, empty arrays, and noncontiguous
        tensor views while preserving their original shape in the header.
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        header = json.dumps(
            {"name": name, "dtype": str(value.dtype), "shape": list(value.shape)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        # Flatten first so scalar parameters and buffers can be reinterpreted
        # as bytes; reshape preserves the exact stored tensor contents.
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _provenance(name: BackboneName, model: nn.Module) -> ModelProvenance:
    """Combine the approved model descriptor with loaded-weight identity.

    Args:
        name: Registered backbone identifier.
        model: Loaded backbone whose exact state is being fingerprinted.

    Returns:
        Model descriptor, state hash, package versions, and resolved source commit.

    Raises:
        OSError: If the checked-in model descriptor cannot be read.
        KeyError: If ``name`` lacks an approved provenance entry.

    Notes:
        Hub branch names are mutable, so the locally resolved commit is recorded
        when a cached repository checkout is available.
    """
    project_root = Path(__file__).resolve().parents[2]
    manifest_path = project_root / "code" / "model_provenance.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        torchvision_version = package_metadata.version("torchvision")
    except package_metadata.PackageNotFoundError:
        torchvision_version = None
    resolved_hub_commit = None
    hub_repo = {
        "dinov2_vitb14": ("facebookresearch", "dinov2", "main"),
        "dino_vitb16": ("facebookresearch", "dino", "main"),
    }.get(name)
    if hub_repo is not None:
        owner, repository, requested_ref = hub_repo
        cached_repo = Path(torch.hub.get_dir()) / f"{owner}_{repository}_{requested_ref}"
        if (cached_repo / "hubconf.py").is_file():
            try:
                resolved_hub_commit = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=cached_repo,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                pass
    return {
        "manifest": manifest["backbones"][name],
        "model_state_sha256": model_state_sha256(model),
        "state_hash_scope": "sorted state_dict parameter and buffer tensors after model loading",
        "resolved_hub_source_commit": resolved_hub_commit,
        "libraries": {
            "torch": str(torch.__version__),
            "torchvision": torchvision_version,
        },
    }


@overload
def load_backbone(
    name: BackboneName,
    device: torch.device,
    with_provenance: Literal[False] = False,
) -> tuple[Embedding, ImageTransform, int]:
    """Load the common embedding and transform contract without provenance.

    Args:
        name: Registered frozen encoder identifier.
        device: Device used for model inference.
        with_provenance: Literal false selects the three-value return contract.

    Returns:
        Embedding callable, image transform, and feature dimension.

    Notes:
        This overload lets typed callers omit the provenance tuple when they
        only need to extract features.
    """
    ...


@overload
def load_backbone(
    name: BackboneName,
    device: torch.device,
    with_provenance: Literal[True],
) -> tuple[Embedding, ImageTransform, int, ModelProvenance]:
    """Load the embedding contract and exact model provenance descriptor.

    Args:
        name: Registered frozen encoder identifier.
        device: Device used for model inference.
        with_provenance: Literal true selects the four-value return contract.

    Returns:
        Embedding callable, image transform, feature dimension, and model
        provenance record.

    Notes:
        Run creation uses this overload so cache identities include the loaded
        model state and approved preprocessing descriptor.
    """
    ...


def load_backbone(
    name: BackboneName,
    device: torch.device,
    with_provenance: bool = False,
) -> tuple[Embedding, ImageTransform, int] | tuple[Embedding, ImageTransform, int, ModelProvenance]:
    """Load one frozen image encoder and its canonical image transform.

    Args:
        name: Registered backbone key from the model registry.
        device: Device on which model inference will run.
        with_provenance: Include a model state fingerprint when true.

    Returns:
        Embedding callable, transform callable, and feature dimension; optionally
        followed by the model provenance dictionary.

    Raises:
        ImportError: If an optional backbone package is unavailable.
        RuntimeError: If a pretrained model cannot be fetched or initialized.

    Notes:
        Model parameters are frozen and set to evaluation mode before returning.
        The input image batch has shape ``[batch, 3, 224, 224]``.
    """
    spec = BACKBONES[name]

    if name == "dinov2_vitb14":
        model = _load_hub_model("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True)
        embed = cast(Embedding, model)
    elif name == "dino_vitb16":
        model = _load_hub_model("facebookresearch/dino:main", "dino_vitb16", pretrained=None)
        embed = cast(Embedding, model)
    elif name == "clip_vitb16":
        open_clip = load_open_clip()
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", "openai")
        if not isinstance(model, nn.Module):
            raise TypeError("OpenCLIP factory returned a value that is not a PyTorch module")
        model = model.float()  # openai weights load fp16
        image_encoder = getattr(model, "encode_image", None)
        if not callable(image_encoder):
            raise TypeError("OpenCLIP model does not expose an encode_image callable")
        # OpenCLIP exposes this method dynamically; the runtime callable check
        # above narrows it to the repository's image embedding contract.
        embed = cast(Embedding, image_encoder)
    else:
        raise ValueError(f"Unknown backbone: {name}")

    model = model.to(device).eval()
    model.requires_grad_(False)
    loaded = (embed, canonical_transform(spec["norm"]), spec["dim"])
    if with_provenance:
        return (*loaded, _provenance(name, model))
    return loaded


def _load_hub_model(repository: str, model_name: str, *, pretrained: bool | None) -> nn.Module:
    """Load a model through PyTorch Hub and check its runtime type.

    Args:
        repository: Hub owner/repository specification.
        model_name: Registered model entrypoint.
        pretrained: Explicit preload setting, or ``None`` to preserve hub defaults.

    Returns:
        Initialized PyTorch module from the hub entrypoint.

    Raises:
        TypeError: If a hub entrypoint unexpectedly returns a non-module value.
        RuntimeError: If the external hub loader fails to resolve or initialize.

    Notes:
        The PyTorch Hub callable is untyped in supported PyTorch releases, so
        this adapter isolates its narrow ignore and validates the dynamic result.
    """
    # PyTorch Hub has no static signature for dynamically registered entrypoints.
    if pretrained is None:
        model = torch.hub.load(repository, model_name)  # type: ignore[no-untyped-call]
    else:
        model = torch.hub.load(  # type: ignore[no-untyped-call]
            repository, model_name, pretrained=pretrained
        )
    if not isinstance(model, nn.Module):
        raise TypeError(f"Hub entrypoint {repository}:{model_name} did not return a module")
    return model
