#!/usr/bin/env python3
"""CIFAR-100 DINOv2 feature extraction and semi-supervised training.

This retained legacy entrypoint preserves an earlier standalone training
interface. The maintained multi-dataset runner is `code/run_experiment.py`.

End-to-end script that:
1. Downloads CIFAR-100 via torchvision
2. Creates a stratified labelled/unlabelled split (10,000 labelled = 100 per class)
3. Extracts frozen DINOv2 ViT-B/14 CLS-token features and caches them
4. Trains the MLP classifier with progressive pseudo-labelling
5. Runs ablations (supervised-only, linear probe) and multi-seed full pipeline

Usage:
    python code/run_cifar100.py --run-all
    python code/run_cifar100.py --ablation full --seeds 42 123 456
    python code/run_cifar100.py --ablation supervised_only
    python code/run_cifar100.py --extract-only   # just extract features
"""

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from ssl_lib.metrics import classification_report_dict
from ssl_lib.types import (
    ConfigName,
    FloatArray,
    IntArray,
    LegacyTrainingResult,
    TrainingConfig,
    TrainingHistoryRow,
)
from ssl_lib.vision import load_torchvision

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
FEATURE_CACHE_DIR: Path = PROJECT_ROOT / "data" / "feature_cache_cifar100"
RESULTS_DIR: Path = PROJECT_ROOT / "results" / "cifar100"
CHECKPOINT_DIR: Path = RESULTS_DIR / "checkpoints"

CIFAR100_COARSE: None = None  # not used; we use fine labels


def _load_legacy_backbone(device: torch.device) -> nn.Module:
    """Load the exact Hub model used by the original CIFAR-100 pipeline.

    Args:
        device: Device receiving the frozen DINOv2 encoder.

    Returns:
        Loaded PyTorch module in evaluation mode with gradients disabled.

    Raises:
        ImportError: If the runtime lacks a supported torch Hub installation.
        RuntimeError: If the original pretrained checkpoint cannot be loaded.
        TypeError: If the dynamic Hub entrypoint returns a non-module.

    Notes:
        PyTorch Hub returns an untyped dynamic result; this adapter contains the
        single narrow no-untyped-call suppression and verifies its runtime type.
        The repository/revision and ``pretrained=True`` arguments intentionally
        preserve the standalone experiment's historical model-loading behavior.
    """
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True)  # type: ignore[no-untyped-call]  # Hub entrypoints are dynamically registered.
    if not isinstance(model, nn.Module):
        raise TypeError("DINOv2 Hub loader did not return a PyTorch module")
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


# ── Default Hyperparameters ───────────────────────────────────────────────────
DEFAULTS: TrainingConfig = dict(
    epochs=400,
    batch_size=64,
    feature_dim=768,
    num_classes=100,
    lr=3e-4,
    weight_decay=1e-4,
    lr_min=1e-6,
    threshold_start=0.50,
    threshold_end=0.98,
    ema_decay=0.9995,
    temperature=0.5,
    label_smoothing=0.1,
    lambda_u=2.5,
    grad_clip_norm=1.0,
    eval_every=2,
    labeled_per_class=100,  # 100 × 100 = 10,000 labelled
)


# ── Feature Extraction ───────────────────────────────────────────────────────
def extract_features() -> None:
    """Download CIFAR-100 and create its historical frozen-feature cache.

    Returns:
        ``None`` after all three split caches and class names are written.

    Raises:
        OSError: If dataset files, pretrained weights, or output paths fail.
        RuntimeError: If torchvision or the model loader cannot initialize.

    Notes:
        This legacy entrypoint may download CIFAR-100 and DINOv2 weights. A
        fixed NumPy seed selects exactly ``labeled_per_class`` examples per
        class; feature extraction preserves sample order for label alignment.
        The function skips work when all three expected cache files exist.
    """
    vision = load_torchvision()
    transforms = vision.transforms

    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Check if already cached
    needed = ["train_labeled_features.npz", "train_unlabeled_features.npz", "test_features.npz"]
    if all((FEATURE_CACHE_DIR / f).exists() for f in needed):
        print("CIFAR-100 feature cache already exists. Skipping extraction.")
        return

    print("Downloading CIFAR-100...")
    train_ds = vision.datasets.CIFAR100(
        root=str(PROJECT_ROOT / "data" / "cifar100_original"), train=True, download=True
    )
    test_ds = vision.datasets.CIFAR100(
        root=str(PROJECT_ROOT / "data" / "cifar100_original"), train=False, download=True
    )

    class_names = train_ds.classes  # list of 100 fine-grained class names
    num_classes = 100
    labeled_per_class = DEFAULTS["labeled_per_class"]

    # ── Stratified split ──────────────────────────────────────────────────
    print(
        f"Creating stratified split: {labeled_per_class} labelled per class "
        f"({labeled_per_class * num_classes} total)..."
    )
    rng = np.random.RandomState(0)
    train_targets = np.array(train_ds.targets)
    labeled_indices: list[int] = []
    unlabeled_indices: list[int] = []
    for c in range(num_classes):
        cls_idx = np.where(train_targets == c)[0]
        rng.shuffle(cls_idx)
        labeled_indices.extend(cls_idx[:labeled_per_class])
        unlabeled_indices.extend(cls_idx[labeled_per_class:])
    labeled_idx = np.asarray(labeled_indices, dtype=np.int64)
    unlabeled_idx = np.asarray(unlabeled_indices, dtype=np.int64)
    print(f"  Labelled: {len(labeled_idx)}  Unlabelled: {len(unlabeled_idx)}")

    # ── Load DINOv2 backbone ──────────────────────────────────────────────
    print("Loading DINOv2 ViT-B/14...")
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    backbone = _load_legacy_backbone(device)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def extract_batch(images: list[Image.Image], batch_size: int = 128) -> FloatArray:
        """Embed an ordered list of images in bounded-size batches.

        Args:
            images: PIL images in their dataset split order.
            batch_size: Maximum number of images passed through the encoder.

        Returns:
            CPU feature matrix shaped ``[len(images), 768]``.

        Raises:
            ValueError: If the batch size is not positive.

        Notes:
            No gradients are computed. The local adapter casts the dynamically
            loaded Hub model output to the known float feature-array contract.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        all_feats: list[FloatArray] = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            tensors = torch.stack([transform(img) for img in batch]).to(device)
            with torch.no_grad():
                feats = backbone(tensors)
            # The Hub model is dynamically loaded; its configured forward path
            # returns floating features in the registered 768-dimensional space.
            all_feats.append(cast(FloatArray, feats.cpu().numpy()))
            if (start // batch_size) % 20 == 0:
                print(f"    {start + len(batch)}/{len(images)}")
        return cast(FloatArray, np.concatenate(all_feats, axis=0))

    # ── Extract features ──────────────────────────────────────────────────
    print("Extracting labelled training features...")
    lab_images = [train_ds.data[i] for i in labeled_idx]
    # CIFAR-100 stores as numpy arrays, convert to PIL
    lab_images_pil = [Image.fromarray(img) for img in lab_images]
    lab_features = extract_batch(lab_images_pil)
    lab_labels = train_targets[labeled_idx]
    np.savez_compressed(
        FEATURE_CACHE_DIR / "train_labeled_features.npz", features=lab_features, labels=lab_labels
    )

    print("Extracting unlabelled training features...")
    unl_images = [train_ds.data[i] for i in unlabeled_idx]
    unl_images_pil = [Image.fromarray(img) for img in unl_images]
    unl_features = extract_batch(unl_images_pil)
    unl_labels = train_targets[unlabeled_idx]  # kept for analysis, not used in training
    np.savez_compressed(
        FEATURE_CACHE_DIR / "train_unlabeled_features.npz", features=unl_features, labels=unl_labels
    )

    print("Extracting test features...")
    test_images_pil = [Image.fromarray(img) for img in test_ds.data]
    test_features = extract_batch(test_images_pil)
    test_labels = np.array(test_ds.targets)
    np.savez_compressed(
        FEATURE_CACHE_DIR / "test_features.npz", features=test_features, labels=test_labels
    )

    print(f"Feature cache saved to: {FEATURE_CACHE_DIR}")
    print(f"  Labelled:   {lab_features.shape}")
    print(f"  Unlabelled: {unl_features.shape}")
    print(f"  Test:       {test_features.shape}")

    # Save class names for later use
    with open(FEATURE_CACHE_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f)


# ── Model ─────────────────────────────────────────────────────────────────────
class ClassifierMLP(nn.Module):
    """Four-layer MLP classifier used by historical CIFAR-100 experiments.

    Notes:
        Layer widths and normalization/dropout order remain unchanged to
        preserve the standalone experiment implementation.
    """

    def __init__(self, input_dim: int = 768, num_classes: int = 100) -> None:
        """Construct the historical CIFAR-100 MLP head.

        Args:
            input_dim: Width of one frozen DINOv2 feature vector.
            num_classes: Number of CIFAR-100 logits emitted by the final layer.

        Notes:
            The head is trainable while the image encoder remains frozen.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class scores for one feature batch.

        Args:
            x: Float feature tensor shaped ``[batch, input_dim]``.

        Returns:
            Logits shaped ``[batch, num_classes]``.

        Notes:
            Dropout and BatchNorm follow the active module mode.
        """
        # Torch's dynamic Module.forward stub yields Any for Sequential layers.
        return cast(torch.Tensor, self.net(x))


class LinearProbe(nn.Module):
    """Single-layer frozen-feature classifier for the linear-probe baseline.

    Notes:
        No hidden layer, normalization, or unlabeled consistency loss is added.
    """

    def __init__(self, input_dim: int = 768, num_classes: int = 100) -> None:
        """Create the linear mapping from frozen features to CIFAR-100 logits.

        Args:
            input_dim: Width of the cached feature rows.
            num_classes: Number of output classes.

        Notes:
            Defaults match the standalone 768-dimensional CIFAR-100 cache.
        """
        super().__init__()
        self.net = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute linear class scores for one batch.

        Args:
            x: Float tensor shaped ``[batch, input_dim]``.

        Returns:
            Logit tensor shaped ``[batch, num_classes]``.

        Notes:
            The one-layer model has no batch-dependent behavior.
        """
        # Keep the output type explicit across the untyped Module.forward API.
        return cast(torch.Tensor, self.net(x))


# ── EMA Update ────────────────────────────────────────────────────────────────
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Update EMA teacher parameters and BatchNorm buffers from the student.

    Args:
        ema_model: Teacher used to generate confidence-filtered pseudo-labels.
        model: Student updated by the optimizer.
        decay: Retention factor in the interval ``[0, 1)``.

    Returns:
        ``None`` after all corresponding state entries have been updated.

    Raises:
        ValueError: If the EMA retention coefficient is invalid.

    Notes:
        Floating-point weights and running means/variances use exponential
        averaging. BatchNorm's integer update counter is copied exactly.
    """
    if not 0 <= decay < 1:
        raise ValueError("EMA decay must be in [0, 1)")
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for (name, ema_b), (_, b) in zip(ema_model.named_buffers(), model.named_buffers()):
            if "num_batches_tracked" in name:
                ema_b.data.copy_(b.data)
            else:
                ema_b.data.mul_(decay).add_(b.data, alpha=1.0 - decay)


# ── Training ──────────────────────────────────────────────────────────────────
def train_epoch(
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    X_lab: FloatArray,
    y_lab: IntArray,
    X_unlab: FloatArray | None,
    threshold: float,
    cfg: TrainingConfig,
    device: torch.device,
) -> tuple[float, float, int, int]:
    """Train the historical classifier for one labelled/pseudo-label epoch.

    Args:
        model: Student classifier updated with gradients.
        ema_model: Teacher state used when EMA is enabled.
        optimizer: Optimizer for student parameters.
        criterion: Smoothed cross-entropy loss.
        X_lab: Labelled feature matrix shaped ``[N_labelled, feature_dim]``.
        y_lab: Integer labels aligned with labelled feature rows.
        X_unlab: Optional unlabelled feature matrix.
        threshold: Confidence gate for accepting teacher predictions.
        cfg: Validated historical hyperparameter record.
        device: Device used by model and minibatch tensors.

    Returns:
        Epoch loss sum, labelled accuracy percentage, accepted pseudo-labels,
        and total unlabelled candidates examined.

    Raises:
        ValueError: If a requested unlabelled minibatch cannot be sampled.

    Notes:
        The teacher switches to eval mode for stable BatchNorm statistics and
        returns to train mode after inference. Optional probability squaring
        sharpens the distribution before thresholding; EMA follows each update.
    """
    model.train()
    total_loss = 0.0
    correct = total = pseudo_used = pseudo_total = 0
    batch_size = cfg["batch_size"]
    perm = np.random.permutation(len(X_lab))

    for start in range(0, len(X_lab), batch_size):
        idx = perm[start : start + batch_size]
        xb = torch.FloatTensor(X_lab[idx]).to(device)
        yb = torch.LongTensor(y_lab[idx]).to(device)

        logits_lab = model(xb)
        loss_sup = criterion(logits_lab, yb)

        loss_pseudo = torch.tensor(0.0, device=device)
        if cfg["lambda_u"] > 0 and X_unlab is not None:
            u_idx = np.random.choice(len(X_unlab), len(idx), replace=False)
            xu = torch.FloatTensor(X_unlab[u_idx]).to(device)

            teacher = ema_model if cfg.get("use_ema", True) else model
            teacher.eval()
            with torch.no_grad():
                logits_teacher = teacher(xu)
                probs_u = F.softmax(logits_teacher / cfg["temperature"], dim=1)
                if cfg.get("use_calibration", True):
                    probs_u = probs_u**2
                    probs_u = probs_u / probs_u.sum(dim=1, keepdim=True)
                conf, pu = probs_u.max(dim=1)
                mask = conf >= threshold
            teacher.train()

            pseudo_used += int(mask.sum().item())
            pseudo_total += len(mask)

            if mask.sum() > 0:
                loss_pseudo = criterion(model(xu)[mask], pu[mask])

        loss = loss_sup + cfg["lambda_u"] * loss_pseudo

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip_norm"])
        optimizer.step()

        if cfg.get("use_ema", True):
            update_ema(ema_model, model, cfg["ema_decay"])

        total_loss += loss.item()
        preds = logits_lab.argmax(1)
        correct += preds.eq(yb).sum().item()
        total += len(yb)

    train_acc = 100.0 * correct / total if total > 0 else 0.0
    return total_loss, train_acc, pseudo_used, pseudo_total


def evaluate(
    model: nn.Module, X: FloatArray, y: IntArray, batch_size: int, device: torch.device
) -> float:
    """Calculate held-out classification accuracy in bounded batches.

    Args:
        model: Classifier placed in evaluation mode.
        X: Feature matrix shaped ``[sample, feature_dim]``.
        y: Integer labels aligned with feature rows.
        batch_size: Maximum evaluation batch size.
        device: Device used by the classifier.

    Returns:
        Accuracy percentage over all supplied examples.

    Notes:
        No gradients are recorded. The classifier remains in eval mode after
        this measurement so the caller controls when training resumes.
    """
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.FloatTensor(X[start : start + batch_size]).to(device)
            yb = torch.LongTensor(y[start : start + batch_size]).to(device)
            correct += model(xb).argmax(1).eq(yb).sum().item()
            total += len(yb)
    return 100.0 * correct / total


# ── Single run ────────────────────────────────────────────────────────────────
def run_single(
    cfg: TrainingConfig,
    seed: int,
    X_lab: FloatArray,
    y_lab: IntArray,
    X_unlab: FloatArray | None,
    X_val: FloatArray,
    y_val: IntArray,
    X_test: FloatArray,
    y_test: IntArray,
    device: torch.device,
    class_names: list[str],
    tag: str = "full",
    verbose: bool = True,
) -> LegacyTrainingResult:
    """Train one standalone CIFAR-100 recipe and save its selected result.

    Args:
        cfg: Validated standalone settings and ablation overrides.
        seed: Seed applied to Python, NumPy, and PyTorch global generators.
        X_lab: Labelled feature matrix.
        y_lab: Labels aligned with ``X_lab``.
        X_unlab: Optional unlabelled feature matrix for pseudo-label training.
        X_val: Validation features used only for model checkpoint selection.
        y_val: Validation labels aligned with ``X_val``.
        X_test: Held-out test features used only for final evaluation.
        y_test: Test labels aligned with ``X_test``.
        device: Compute device for the classifier head.
        class_names: Ordered CIFAR-100 class labels for the sklearn report.
        tag: Stable run identifier used in checkpoint and log paths.
        verbose: Print training progress when true.

    Returns:
        Historical result record with epoch history and classification report.

    Raises:
        OSError: If checkpoint, log, or result paths cannot be accessed.
        ValueError: If training inputs are inconsistent with the configured head.

    Notes:
        Validation performance chooses the best EMA or student checkpoint. The
        held-out test split is scored only after training and checkpoint restore.
        Feature arrays are not mutated; random generators are reset to ``seed``.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if cfg.get("linear_probe", False):
        model: nn.Module = LinearProbe(cfg["feature_dim"], cfg["num_classes"]).to(device)
    else:
        model = ClassifierMLP(cfg["feature_dim"], cfg["num_classes"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=cfg["lr_min"]
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)

    best_acc = 0.0
    best_epoch = 0
    epoch_times: list[float] = []
    history: list[TrainingHistoryRow] = []
    log_lines: list[str] = []

    def log(msg: str = "") -> None:
        """Print a progress line conditionally and retain it for the run log.

        Args:
            msg: Already-formatted progress text.

        Returns:
            ``None`` after optional printing and in-memory log accumulation.

        Notes:
            Quiet mode suppresses only the console; the full log is still saved.
        """
        if verbose:
            print(msg)
        log_lines.append(str(msg))

    log(f"\n{'=' * 70}")
    log(f"CIFAR-100 | Config: {tag}  |  Seed: {seed}")
    log(f"{'=' * 70}")

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        progress = (epoch - 1) / max(cfg["epochs"] - 1, 1)
        fixed_threshold = cfg.get("fixed_threshold")
        if fixed_threshold is not None:
            threshold = float(fixed_threshold)
        else:
            threshold = cfg["threshold_start"] + (cfg["threshold_end"] - cfg["threshold_start"]) * (
                progress**0.5
            )

        total_loss, train_acc, pseudo_used, pseudo_total = train_epoch(
            model,
            ema_model,
            optimizer,
            criterion,
            X_lab,
            y_lab,
            X_unlab,
            threshold,
            cfg,
            device,
        )
        scheduler.step()

        elapsed = time.time() - t0
        epoch_times.append(elapsed)

        val_acc = None
        if epoch % cfg["eval_every"] == 0:
            eval_model = ema_model if cfg.get("use_ema", True) else model
            val_acc = evaluate(eval_model, X_val, y_val, cfg["batch_size"], device)
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                ckpt_path = CHECKPOINT_DIR / f"best_model_{tag}_s{seed}.pth"
                torch.save(eval_model.state_dict(), ckpt_path)

        record: TrainingHistoryRow = {
            "epoch": epoch,
            "loss": total_loss,
            "train_acc": train_acc,
            "threshold": threshold,
            "pseudo_used": pseudo_used,
            "pseudo_total": pseudo_total,
            "pseudo_pct": 100.0 * pseudo_used / max(pseudo_total, 1),
            "val_acc": val_acc,
            "time": elapsed,
        }
        history.append(record)

        if verbose and (
            epoch % 50 == 0 or epoch == 1 or (val_acc is not None and val_acc >= best_acc)
        ):
            ta_str = f"  val={val_acc:.2f}%" if val_acc is not None else ""
            log(
                f"  Epoch {epoch:3d}/{cfg['epochs']}  loss={total_loss:.2f}  "
                f"train_acc={train_acc:.1f}%  τ={threshold:.3f}  "
                f"pseudo={pseudo_used}/{pseudo_total}{ta_str}"
            )

    # Final evaluation with best model
    eval_model_final = ema_model if cfg.get("use_ema", True) else model
    ckpt_path = CHECKPOINT_DIR / f"best_model_{tag}_s{seed}.pth"
    if ckpt_path.exists():
        eval_model_final.load_state_dict(
            torch.load(ckpt_path, map_location=device, weights_only=True)
        )
    eval_model_final.eval()

    all_preds: list[int] = []
    all_true: list[int] = []
    with torch.no_grad():
        for start in range(0, len(X_test), cfg["batch_size"]):
            xb = torch.FloatTensor(X_test[start : start + cfg["batch_size"]]).to(device)
            all_preds.extend(eval_model_final(xb).argmax(1).cpu().tolist())
            all_true.extend(y_test[start : start + cfg["batch_size"]].tolist())

    final_acc = 100.0 * sum(p == t for p, t in zip(all_preds, all_true)) / len(all_true)
    report = classification_report_dict(all_true, all_preds, target_names=class_names, digits=4)

    avg_time = sum(epoch_times) / len(epoch_times)
    total_time = sum(epoch_times) / 60

    log(
        f"\n  Best val: {best_acc:.2f}% @ epoch {best_epoch}  |  "
        f"Test: {final_acc:.2f}%  |  Avg epoch: {avg_time:.1f}s  |  "
        f"Total: {total_time:.1f} min"
    )

    log_path = RESULTS_DIR / f"training_log_{tag}_s{seed}.txt"
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines))

    return {
        "tag": tag,
        "seed": seed,
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "test_acc": final_acc,
        "avg_epoch_time": avg_time,
        "total_time_min": total_time,
        "history": history,
        "report": report,
    }


# ── Ablation configs ──────────────────────────────────────────────────────────
def get_ablation_configs() -> dict[ConfigName, TrainingConfig]:
    """Return registered overrides for the standalone CIFAR-100 recipes.

    Returns:
        Mapping from configuration literal to its changed training fields.

    Notes:
        Overrides retain the historic experiment definitions. The unified
        runner owns new or revision-specific experiment configurations.
    """
    return {
        "full": {},
        "supervised_only": {"lambda_u": 0.0},
        "linear_probe": {"lambda_u": 0.0, "linear_probe": True},
        "no_calibration": {"use_calibration": False},
        "fixed_threshold": {"fixed_threshold": 0.95},
        "no_ema": {"use_ema": False},
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> list[LegacyTrainingResult] | None:
    """Run the deprecated CIFAR-100 extraction/training command line.

    Returns:
        ``None`` when extraction-only was requested, otherwise all run results.

    Raises:
        SystemExit: Through argparse for invalid CLI values.
        OSError: If source data, checkpoints, or output paths cannot be accessed.

    Notes:
        Extraction can download CIFAR-100 and DINOv2 weights. After cache loading,
        a fixed seed creates the validation/test split, and only validation
        accuracy controls checkpoint selection. Revision work uses the unified
        experiment runner instead of changing this historical protocol.
    """
    parser = argparse.ArgumentParser(description="DINOv2 SSL on CIFAR-100")
    parser.add_argument(
        "--val-size", type=int, default=1000, help="Validation set size (from test pool)"
    )
    parser.add_argument(
        "--ablation", type=str, default="full", choices=list(get_ablation_configs().keys())
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--run-all", action="store_true", help="Run multi-seed full + ablations")
    parser.add_argument(
        "--extract-only", action="store_true", help="Only extract features, do not train"
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    # Feature extraction (always check cache first)
    extract_features()

    if args.extract_only:
        return None

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Load cached features
    print("Loading CIFAR-100 cached features...")
    lab = np.load(FEATURE_CACHE_DIR / "train_labeled_features.npz")
    unl = np.load(FEATURE_CACHE_DIR / "train_unlabeled_features.npz")
    tst = np.load(FEATURE_CACHE_DIR / "test_features.npz")
    X_lab, y_lab = lab["features"], lab["labels"]
    X_unlab = unl["features"]
    X_all_test, y_all_test = tst["features"], tst["labels"]

    # Load class names
    with open(FEATURE_CACHE_DIR / "class_names.json") as f:
        class_names = json.load(f)

    # Stratified val/test split
    val_size = args.val_size
    num_classes = DEFAULTS["num_classes"]
    rng = np.random.RandomState(0)
    val_indices: list[int] = []
    test_indices: list[int] = []
    per_class = val_size // num_classes  # 10 per class
    for c in range(num_classes):
        cls_idx = np.where(y_all_test == c)[0]
        rng.shuffle(cls_idx)
        val_indices.extend(cls_idx[:per_class])
        test_indices.extend(cls_idx[per_class:])
    val_idx = np.asarray(val_indices, dtype=np.int64)
    test_idx = np.asarray(test_indices, dtype=np.int64)
    X_val, y_val = X_all_test[val_idx], y_all_test[val_idx]
    X_test, y_test = X_all_test[test_idx], y_all_test[test_idx]
    print(f"  Labelled: {X_lab.shape}  Unlabelled: {X_unlab.shape}")
    print(f"  Val: {X_val.shape}  Test: {X_test.shape}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results: list[LegacyTrainingResult] = []

    if args.run_all:
        # Multi-seed full pipeline
        for seed in [42, 123, 456]:
            cfg: TrainingConfig = {**DEFAULTS}
            result = run_single(
                cfg,
                seed,
                X_lab,
                y_lab,
                X_unlab,
                X_val,
                y_val,
                X_test,
                y_test,
                device,
                class_names,
                tag="full",
                verbose=not args.quiet,
            )
            all_results.append(result)

        # Ablations (single seed)
        for abl_name, overrides in get_ablation_configs().items():
            if abl_name == "full":
                continue
            cfg = {**DEFAULTS, **overrides}
            result = run_single(
                cfg,
                42,
                X_lab,
                y_lab,
                X_unlab,
                X_val,
                y_val,
                X_test,
                y_test,
                device,
                class_names,
                tag=abl_name,
                verbose=not args.quiet,
            )
            all_results.append(result)
    else:
        ablation: ConfigName = args.ablation
        overrides = get_ablation_configs()[ablation]
        cfg = {**DEFAULTS, **overrides}
        for seed in args.seeds:
            result = run_single(
                cfg,
                seed,
                X_lab,
                y_lab,
                X_unlab,
                X_val,
                y_val,
                X_test,
                y_test,
                device,
                class_names,
                tag=ablation,
                verbose=not args.quiet,
            )
            all_results.append(result)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("CIFAR-100 RESULTS SUMMARY")
    print("=" * 70)
    summary: dict[str, list[LegacyTrainingResult]] = {}
    for r in all_results:
        key = r["tag"]
        if key not in summary:
            summary[key] = []
        summary[key].append(r)

    summary_data: dict[str, object] = {}
    for tag, runs in summary.items():
        accs = [r["test_acc"] for r in runs]
        mean = np.mean(accs)
        std = np.std(accs) if len(accs) > 1 else 0.0
        seeds_str = ",".join(str(r["seed"]) for r in runs)
        print(f"  {tag:20s}  test={mean:.2f}% ± {std:.2f}%  (seeds: {seeds_str})")
        summary_data[tag] = {
            "mean_test_acc": float(mean),
            "std_test_acc": float(std),
            "runs": [
                {
                    "seed": r["seed"],
                    "best_val_acc": r["best_val_acc"],
                    "test_acc": r["test_acc"],
                    "best_epoch": r["best_epoch"],
                    "avg_epoch_time": r["avg_epoch_time"],
                    "total_time_min": r["total_time_min"],
                }
                for r in runs
            ],
        }

    summary_path = RESULTS_DIR / "experiment_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")

    # Save histories
    for r in all_results:
        hist_path = RESULTS_DIR / f"history_{r['tag']}_s{r['seed']}.json"
        compact = [{k: v for k, v in h.items()} for h in r["history"]]
        with open(hist_path, "w") as f:
            json.dump(compact, f)

    return all_results


if __name__ == "__main__":
    main()
