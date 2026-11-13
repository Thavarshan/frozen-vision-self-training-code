#!/usr/bin/env python3
"""Measure classifier/backbone compute, latency, memory, and environment.

- Backbone FLOPs via fvcore on a CPU copy (fvcore + MPS is unreliable)
- MLP head FLOPs computed analytically (2 * in * out MACs per linear layer)
- Inference latency: median of 100 warm single-image passes on the device
- Peak memory via torch.mps.driver_allocated_memory (MPS) or cuda max_memory

Outputs results/compute_cost.json and results/environment.json.

Usage: python code/compute_cost.py [--skip-backbones]

Notes:
    FLOP analysis runs on CPU because fvcore and MPS have a known interaction.
    Latency and peak-memory measurements use the selected local accelerator.
    This utility may load pretrained weights unless ``--skip-backbones`` is set.
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ssl_lib.backbones import BACKBONES, load_backbone  # noqa: E402
from ssl_lib.provenance import atomic_json  # noqa: E402
from ssl_lib.train import ClassifierMLP  # noqa: E402
from ssl_lib.types import Embedding  # noqa: E402

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_ROOT: Path = PROJECT_ROOT / "results"


class FlopAnalysis(Protocol):
    """Describe only the fvcore analysis methods used by this utility.

    Notes:
        fvcore is an optional dependency without maintained type stubs; its
        untyped API is contained behind this narrow structural interface.
    """

    def unsupported_ops_warnings(self, enabled: bool) -> "FlopAnalysis":
        """Configure unsupported-operation warning output.

        Args:
            enabled: Whether the analyzer should emit warnings.

        Returns:
            The same analysis object for fluent configuration.

        Notes:
            The cost report disables warnings because unsupported operators are
            already represented by the analysis library's own report values.
        """

    def uncalled_modules_warnings(self, enabled: bool) -> "FlopAnalysis":
        """Configure warnings for modules absent from the traced call path.

        Args:
            enabled: Whether uncalled-module warnings should be emitted.

        Returns:
            The same analysis object for fluent configuration.

        Notes:
            The report is focused on executed forward operations only.
        """

    def total(self) -> float:
        """Return the analyzer's total counted floating-point operations.

        Returns:
            FLOP count for the supplied example input.

        Notes:
            Unsupported operations may make the count an underestimate.
        """


class FlopAnalysisFactory(Protocol):
    """Describe fvcore's single constructor used by the cost adapter.

    Notes:
        The callable is represented as a Protocol so the external package can
        be narrowed locally without exposing dynamic imports to report code.
    """

    def __call__(self, module: nn.Module, example: torch.Tensor) -> FlopAnalysis:
        """Trace one model input and return the narrow analysis interface.

        Args:
            module: PyTorch module whose operations will be counted.
            example: Example tensor used for the trace.

        Returns:
            Analysis object exposing only warning controls and total count.

        Notes:
            fvcore may inspect module internals while tracing but does not
            mutate model parameters or write checkpoint state.
        """


class FvcorePackage(Protocol):
    """Expose the one fvcore symbol consumed by the FLOP adapter.

    Notes:
        This deliberately narrow module interface prevents the optional
        untyped dependency from spreading ``Any`` through the cost report.
    """

    FlopCountAnalysis: FlopAnalysisFactory


class CallableModelWrapper(nn.Module):
    """Expose an embedding callable to module-based FLOP tracing.

    Notes:
        The underlying model is registered as a child module so parameters are
        visible to profiling, while its bound embedding method remains the
        operation executed in ``forward``.
    """

    def __init__(self, encoder: Embedding, model: nn.Module) -> None:
        """Store one embedding callable and its parameter-owning module.

        Args:
            encoder: Feature callable invoked during FLOP tracing.
            model: PyTorch module that owns the callable's model parameters.

        Notes:
            Registering the module as ``self.model`` keeps its parameters visible.
        """
        super().__init__()
        self.encoder = encoder
        self.model = model

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Apply the wrapped frozen-feature encoder.

        Args:
            batch: Image tensor shaped ``[batch, 3, 224, 224]``.

        Returns:
            Feature tensor shaped ``[batch, feature_dimension]``.

        Notes:
            The wrapper is used only for static FLOP tracing.
        """
        return self.encoder(batch)


def mlp_stats(input_dim: int, num_classes: int) -> tuple[nn.Module, int, int]:
    """Calculate trainable head parameters and analytical linear-layer FLOPs.

    Args:
        input_dim: Frozen representation width.
        num_classes: Classifier output width.

    Returns:
        Constructed MLP module, parameter count, and per-image FLOP estimate.

    Notes:
        Each linear multiply-add counts as two FLOPs. BatchNorm, activation, and
        dropout operations are excluded from this closed-form estimate.
    """
    model = ClassifierMLP(input_dim, num_classes)
    params = sum(p.numel() for p in model.parameters())
    dims = [input_dim, 1024, 1024, 512, num_classes]
    flops = sum(2 * a * b for a, b in zip(dims[:-1], dims[1:]))
    return model, params, flops


def latency(
    fn: Callable[[torch.Tensor], object],
    x: torch.Tensor,
    n: int = 100,
    warmup: int = 10,
) -> float:
    """Measure median device-synchronized execution time in milliseconds.

    Args:
        fn: Callable that consumes one input tensor.
        x: Example tensor resident on the target device.
        n: Number of timed invocations after warmup.
        warmup: Number of untimed invocations before measurement.

    Returns:
        Median wall-clock milliseconds per invocation.

    Raises:
        ValueError: If timing count is nonpositive or warmup count is negative.

    Notes:
        MPS and CUDA synchronizations ensure queued asynchronous kernels finish
        before each elapsed-time sample is recorded.
    """
    if n < 1 or warmup < 0:
        raise ValueError("n must be positive and warmup non-negative")
    for _ in range(warmup):
        fn(x)
    if x.device.type == "mps":
        torch.mps.synchronize()
    elif x.device.type == "cuda":
        torch.cuda.synchronize(x.device)
    times: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn(x)
        if x.device.type == "mps":
            torch.mps.synchronize()
        elif x.device.type == "cuda":
            torch.cuda.synchronize(x.device)
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def _sysctl(name: str) -> str | None:
    """Read one named macOS system setting when the ``sysctl`` command exists.

    Args:
        name: System property name passed as a separate process argument.

    Returns:
        Trimmed command output or ``None`` if the utility/property is unavailable.

    Notes:
        The command is invoked without a shell, so names are not interpolated.
    """
    if not shutil.which("sysctl"):
        return None
    result = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _cpu_name() -> str:
    """Return a best-effort processor model name for the environment report.

    Returns:
        Processor brand/model string or a platform fallback.

    Notes:
        Platform-specific sources are tried in order, then ``platform.machine``
        supplies a stable architecture name when branding is unavailable.
    """
    cpu = _sysctl("machdep.cpu.brand_string") or platform.processor()
    if cpu:
        return cpu
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.machine() or "unknown"


def _memory_gb() -> float | None:
    """Return total physical memory in rounded GiB when the OS exposes it.

    Returns:
        Physical memory estimate rounded to one decimal place, or ``None``.

    Notes:
        POSIX page counts are preferred; macOS ``hw.memsize`` is a fallback.
    """
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
        return round(page_size * page_count / 2**30, 1)
    except (AttributeError, OSError, ValueError):
        value = _sysctl("hw.memsize")
        try:
            return round(int(value) / 2**30, 1) if value else None
        except ValueError:
            return None


def _package_version(name: str) -> str | None:
    """Read a package version for optional environment provenance.

    Args:
        name: Installed distribution name.

    Returns:
        Version text, or ``None`` if the package is not installed.

    Notes:
        Version collection does not import or install the named package.
    """
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment(device: torch.device) -> dict[str, str | float | None]:
    """Collect software, processor, memory, and accelerator identity.

    Args:
        device: Device selected for latency measurements.

    Returns:
        JSON-compatible environment information for the cost artifact.

    Notes:
        Optional libraries are recorded only when installed. CUDA runtime and
        package versions describe this execution environment, not model weights.
    """
    env = dict(
        platform=platform.platform(),
        cpu=_cpu_name(),
        memory_gb=_memory_gb(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        torchvision=_package_version("torchvision"),
        numpy=np.__version__,
        accelerator=str(device),
        cuda_runtime=getattr(torch.version, "cuda", None),
    )
    open_clip_version = _package_version("open_clip_torch")
    if open_clip_version is not None:
        env["open_clip"] = open_clip_version
    return env


def _model_module(encoder: Embedding) -> nn.Module:
    """Find the PyTorch module owning a loaded embedding callable.

    Args:
        encoder: Callable returned by the frozen-backbone loader.

    Returns:
        Module that owns parameters used by the embedding operation.

    Raises:
        TypeError: If the callable exposes no owning ``nn.Module``.

    Notes:
        DINO encoders are modules directly, while CLIP exposes a bound method;
        this adapter handles both cases before profiling.
    """
    if isinstance(encoder, nn.Module):
        return encoder
    owner = getattr(encoder, "__self__", None)
    if isinstance(owner, nn.Module):
        return owner
    raise TypeError("embedding callable does not expose its owning PyTorch module")


def _count_flops(module: nn.Module, example: torch.Tensor) -> float | None:
    """Run optional fvcore FLOP analysis behind a typed library adapter.

    Args:
        module: PyTorch module receiving the example tensor.
        example: CPU image batch used for a single traced forward pass.

    Returns:
        Total counted operations, or ``None`` when fvcore fails or is absent.

    Notes:
        fvcore is optional and its analysis class has no maintained stubs. The
        dynamic import and cast are isolated here; unsupported library behavior
        cannot leak untyped values into the rest of the cost report.
    """
    try:
        imported_package = import_module("fvcore.nn")
        # import_module returns ModuleType and fvcore ships no stubs. This
        # single boundary cast is safe for the known constructor used here.
        package = cast(FvcorePackage, imported_package)
        analysis = package.FlopCountAnalysis(module, example)
        return float(
            analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False).total()
        )
    except Exception as exc:
        print(f"  fvcore failed ({exc}); flops=None")
        return None


def main() -> None:
    """Measure model/head costs and optionally write JSON reports.

    Returns:
        ``None`` after printing measurements and optional output paths.

    Raises:
        SystemExit: Through argparse when CLI parsing fails.
        OSError: If selected output files cannot be written.

    Notes:
        Unless skipped, this command loads pretrained backbones and should not
        run in lightweight CI. Synthetic tests mock model loading and do not
        download checkpoints. Backbone FLOPs use CPU, while latency and peak
        memory measurements use the active device.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-backbones", action="store_true")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="optional destination; omitted means report only",
    )
    args = ap.parse_args()

    device = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    out: dict[str, dict[str, dict[str, int | float | None]]] = {
        "head": {},
        "backbones": {},
    }

    for dim, C in [(768, 10), (768, 100), (768, 200), (512, 10)]:
        model, params, flops = mlp_stats(dim, C)
        model = model.to(device).eval()
        x = torch.randn(1, dim, device=device)
        with torch.no_grad():
            lat = latency(lambda t: model(t), x)
        out["head"][f"D{dim}_C{C}"] = dict(
            params=params, flops_per_image=flops, latency_ms=round(lat, 3)
        )
        print(
            f"MLP D={dim} C={C}: {params / 1e6:.2f}M params, {flops / 1e6:.1f}M FLOPs, {lat:.3f} ms"
        )

    if not args.skip_backbones:
        for name in BACKBONES:
            print(f"Profiling {name} ...")
            embed, _, dim = load_backbone(name, device)
            x = torch.randn(1, 3, 224, 224, device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                lat = latency(lambda t: embed(t), x)
            if device.type == "mps":
                peak = torch.mps.driver_allocated_memory() / 2**20
            elif device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(device) / 2**20
            else:
                peak = 0.0
            # FLOPs on a CPU copy
            embed_cpu, _, _ = load_backbone(name, torch.device("cpu"))
            module = _model_module(embed_cpu)
            xc = torch.randn(1, 3, 224, 224)
            profile_module = (
                CallableModelWrapper(embed_cpu, module) if name == "clip_vitb16" else module
            )
            backbone_flops = _count_flops(profile_module, xc)
            params = sum(p.numel() for p in module.parameters())
            out["backbones"][name] = dict(
                params=params,
                feature_dim=dim,
                flops_per_image=backbone_flops,
                latency_ms=round(lat, 2),
                driver_allocated_mb=round(peak, 1),
            )
            print(
                f"  {params / 1e6:.1f}M params, "
                f"{(backbone_flops or 0) / 1e9:.1f}G FLOPs, {lat:.1f} ms/img"
            )

    env = environment(device)
    if args.output_dir is not None:
        atomic_json(args.output_dir / "compute_cost.json", out)
        atomic_json(args.output_dir / "environment.json", env)
        print(f"\nWrote cost report to {args.output_dir}")
    else:
        print("\nRead-only report; no files written.")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
