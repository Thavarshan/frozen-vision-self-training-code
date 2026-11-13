#!/usr/bin/env python3
"""DINOv2 semi-supervised learning standalone training script.

This retained legacy entrypoint preserves an earlier standalone training
interface. The maintained multi-dataset runner is `code/run_experiment.py`.

Trains a lightweight MLP classifier on frozen DINOv2 ViT-B/14 features
with progressive pseudo-labelling.  Supports ablation configs and multi-seed runs.

Usage:
    # Full pipeline (default)
    python code/run_cifar10.py

    # Ablation: supervised only (no pseudo-labels)
    python code/run_cifar10.py --ablation supervised_only

    # Ablation: fixed threshold
    python code/run_cifar10.py --ablation fixed_threshold

    # Ablation: no EMA (student self-labels)
    python code/run_cifar10.py --ablation no_ema

    # Ablation: no quadratic calibration
    python code/run_cifar10.py --ablation no_calibration

    # Multi-seed run
    python code/run_cifar10.py --seeds 42 123 456

    # All ablations + multi-seed in one go
    python code/run_cifar10.py --run-all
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
from ssl_lib.metrics import classification_report_dict, per_class_f1_scores
from ssl_lib.types import (
    ConfigName,
    FloatArray,
    IntArray,
    LegacyTrainingResult,
    TrainingConfig,
    TrainingHistoryRow,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data" / "cifar10_4k_dataset"
FEATURE_CACHE_DIR: Path = PROJECT_ROOT / "data" / "feature_cache"
RESULTS_DIR: Path = PROJECT_ROOT / "results" / "cifar10"
CHECKPOINT_DIR: Path = RESULTS_DIR / "checkpoints"

CIFAR10_CLASSES: list[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# ── Default Hyperparameters ───────────────────────────────────────────────────
DEFAULTS: TrainingConfig = dict(
    epochs=400,
    batch_size=64,
    feature_dim=768,
    num_classes=10,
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
)


# ── Model ─────────────────────────────────────────────────────────────────────
class ClassifierMLP(nn.Module):
    """Four-layer MLP classifier used by the historical CIFAR-10 runs.

    Notes:
        The layer widths, dropout values, and BatchNorm placement preserve the
        standalone implementation for compatibility with older run commands.
    """

    def __init__(self, input_dim: int = 768, num_classes: int = 10) -> None:
        """Construct a classifier head for frozen feature vectors.

        Args:
            input_dim: Width of one cached DINOv2 feature vector.
            num_classes: Number of CIFAR-10 logits to emit.

        Notes:
            The module is trained independently of the frozen image encoder.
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
        """Map one feature batch to class logits.

        Args:
            x: Float features shaped ``[batch, input_dim]``.

        Returns:
            Unnormalized class logits shaped ``[batch, num_classes]``.

        Notes:
            BatchNorm and dropout behavior follows the module's current train/eval mode.
        """
        # Torch module-forward stubs are Any for sequential modules; the layer
        # is constructed with a tensor input/output contract above.
        return cast(torch.Tensor, self.net(x))


class LinearProbe(nn.Module):
    """Single linear classifier used as the supervised probe baseline.

    Notes:
        This intentionally contains no hidden layer or feature normalization.
    """

    def __init__(self, input_dim: int = 768, num_classes: int = 10) -> None:
        """Create a linear map from frozen features to class logits.

        Args:
            input_dim: Feature vector width.
            num_classes: Number of output classes.

        Notes:
            Constructor defaults match the original CIFAR-10 cache and labels.
        """
        super().__init__()
        self.net = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute logits for one feature batch.

        Args:
            x: Feature tensor shaped ``[batch, input_dim]``.

        Returns:
            Logit tensor shaped ``[batch, num_classes]``.

        Notes:
            The method has no stateful behavior beyond the linear module.
        """
        # Isolate the same third-party Module.forward typing gap as the MLP.
        return cast(torch.Tensor, self.net(x))


# ── EMA Update ────────────────────────────────────────────────────────────────
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Update teacher weights and buffers from the current student state.

    Args:
        ema_model: Teacher module whose parameters define pseudo-label targets.
        model: Student module updated by optimizer gradients.
        decay: EMA retention coefficient in ``[0, 1)``.

    Returns:
        ``None`` after each corresponding parameter and buffer is updated.

    Raises:
        ValueError: If decay falls outside its valid interpolation interval.

    Notes:
        Floating parameters and BatchNorm running statistics use the EMA
        recurrence. Integer ``num_batches_tracked`` buffers are copied exactly
        because averaging them would produce invalid counts.
    """
    if not 0 <= decay < 1:
        raise ValueError("EMA decay must be in [0, 1)")
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        # EMA-average running statistics (running_mean, running_var)
        # and directly copy tracking counters (num_batches_tracked)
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
    """Train the classifier for one epoch with optional confidence filtering.

    Args:
        model: Student classifier optimized on labelled and accepted pseudo-labels.
        ema_model: Teacher state used when EMA is enabled.
        optimizer: AdamW optimizer for student parameters.
        criterion: Cross-entropy loss with configured label smoothing.
        X_lab: Labelled feature matrix shaped ``[N_labelled, feature_dim]``.
        y_lab: Integer labels shaped ``[N_labelled]`` and aligned with ``X_lab``.
        X_unlab: Optional unlabelled feature matrix, or ``None`` for supervised runs.
        threshold: Minimum teacher confidence for accepting a pseudo-label.
        cfg: Validated training hyperparameters.
        device: Device holding the classifier and current minibatches.

    Returns:
        Total epoch loss, supervised training accuracy percentage, accepted
        pseudo-label count, and total unlabelled candidates examined.

    Raises:
        ValueError: If an unlabelled minibatch cannot be sampled from the input.

    Notes:
        Labelled and unlabelled indices are sampled independently. The teacher
        temporarily enters eval mode so BatchNorm uses running estimates, then
        returns to train mode; optional power calibration sharpens class
        probabilities before the confidence gate. EMA updates occur after each
        optimizer step and preserve integer counters directly.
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

        # ── Supervised loss ───────────────────────────────────────────────
        logits_lab = model(xb)
        loss_sup = criterion(logits_lab, yb)

        # ── Pseudo-label loss (skip if ablation = supervised_only) ────────
        loss_pseudo = torch.tensor(0.0, device=device)
        if cfg["lambda_u"] > 0 and X_unlab is not None:
            u_idx = np.random.choice(len(X_unlab), len(idx), replace=False)
            xu = torch.FloatTensor(X_unlab[u_idx]).to(device)

            teacher = ema_model if cfg.get("use_ema", True) else model
            teacher.eval()  # use running stats for BatchNorm
            with torch.no_grad():
                logits_teacher = teacher(xu)
                probs_u = F.softmax(logits_teacher / cfg["temperature"], dim=1)
                if cfg.get("use_calibration", True):
                    probs_u = probs_u**2
                    probs_u = probs_u / probs_u.sum(dim=1, keepdim=True)
                conf, pu = probs_u.max(dim=1)
                mask = conf >= threshold
            teacher.train()  # restore train mode

            pseudo_used += int(mask.sum().item())
            pseudo_total += len(mask)

            if mask.sum() > 0:
                loss_pseudo = criterion(model(xu)[mask], pu[mask])

        loss = loss_sup + cfg["lambda_u"] * loss_pseudo

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip_norm"])
        optimizer.step()

        # Per-batch EMA update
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
    """Measure classification accuracy in bounded evaluation batches.

    Args:
        model: Classifier evaluated in inference mode.
        X: Feature matrix shaped ``[sample, feature_dim]``.
        y: Integer labels shaped ``[sample]`` and aligned with rows.
        batch_size: Maximum rows passed to the classifier per step.
        device: Device on which model evaluation runs.

    Returns:
        Percentage of samples whose predicted class equals the supplied label.

    Notes:
        Gradients are disabled and the model remains in eval mode after this call.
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
    tag: str = "full",
    verbose: bool = True,
) -> LegacyTrainingResult:
    """Train, select, and report one historical standalone configuration.

    Checkpoint selection is based on *X_val / y_val*.  Final accuracy is
    reported on the held-out *X_test / y_test* to avoid information leakage.

    Args:
        cfg: Validated standalone hyperparameters and ablation overrides.
        seed: Seed applied to Python, NumPy, and PyTorch random generators.
        X_lab: Labelled training features shaped ``[N_labelled, feature_dim]``.
        y_lab: Labels aligned with the labelled feature rows.
        X_unlab: Optional unlabelled training feature matrix.
        X_val: Validation features used only for checkpoint selection.
        y_val: Validation labels aligned with ``X_val``.
        X_test: Held-out test features reserved for final reporting.
        y_test: Test labels aligned with ``X_test``.
        device: Compute device for the classifier head.
        tag: Stable artifact label used in checkpoint and log filenames.
        verbose: Print epoch progress when true.

    Returns:
        Result record containing test accuracy, epoch history, and class report.

    Raises:
        OSError: If checkpoint or training-log files cannot be written/read.
        ValueError: If model inputs do not match the configured feature/class sizes.

    Notes:
        Validation accuracy chooses the best EMA or student checkpoint; the test
        split is evaluated only after selection. The feature arrays are read-only.
        Python, NumPy, and Torch global random generators are reset to ``seed``.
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
        """Print a message conditionally and preserve it for the run log.

        Args:
            msg: One already-formatted log line.

        Returns:
            ``None`` after optional console output and log accumulation.

        Notes:
            Every line is retained even in quiet mode so saved logs remain complete.
        """
        if verbose:
            print(msg)
        log_lines.append(str(msg))

    log(f"\n{'=' * 70}")
    log(f"Config: {tag}  |  Seed: {seed}")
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
        student_val_acc = None
        if epoch % cfg["eval_every"] == 0:
            eval_model = ema_model if cfg.get("use_ema", True) else model
            val_acc = evaluate(eval_model, X_val, y_val, cfg["batch_size"], device)
            # Also evaluate student for comparison
            if cfg.get("use_ema", True):
                student_val_acc = evaluate(model, X_val, y_val, cfg["batch_size"], device)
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
            "student_val_acc": student_val_acc,
            "time": elapsed,
        }
        history.append(record)

        if verbose and (
            epoch % 50 == 0 or epoch == 1 or val_acc is not None and val_acc >= best_acc
        ):
            ta_str = f"  ema_val={val_acc:.2f}%" if val_acc is not None else ""
            st_str = f"  student_val={student_val_acc:.2f}%" if student_val_acc is not None else ""
            log(
                f"  Epoch {epoch:3d}/{cfg['epochs']}  loss={total_loss:.2f}  "
                f"train_acc={train_acc:.1f}%  τ={threshold:.3f}  "
                f"pseudo={pseudo_used}/{pseudo_total}{ta_str}{st_str}"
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
    report = classification_report_dict(all_true, all_preds, target_names=CIFAR10_CLASSES, digits=4)

    avg_time = sum(epoch_times) / len(epoch_times)
    total_time = sum(epoch_times) / 60

    log(
        f"\n  Best val: {best_acc:.2f}% @ epoch {best_epoch}  |  "
        f"Test: {final_acc:.2f}%  |  Avg epoch: {avg_time:.1f}s  |  "
        f"Total: {total_time:.1f} min"
    )

    # Save full log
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
    """Return immutable-by-convention overrides for registered ablations.

    Returns:
        Mapping from configuration literal to its standalone parameter changes.

    Notes:
        Each variant modifies only the named training mechanism while preserving
        every unspecified historical default.
    """
    return {
        "full": {},  # full pipeline
        "supervised_only": {"lambda_u": 0.0},  # no pseudo-labels
        "fixed_threshold": {"fixed_threshold": 0.95},  # FixMatch-style
        "no_ema": {"use_ema": False},  # student self-labels
        "no_calibration": {"use_calibration": False},  # no p² calibration
        "linear_probe": {"lambda_u": 0.0, "linear_probe": True},  # single-layer baseline
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> list[LegacyTrainingResult]:
    """Run the deprecated standalone CIFAR-10 training entrypoint.

    Returns:
        Per-seed result records after summaries and histories are written.

    Raises:
        SystemExit: Through argparse for invalid command-line options.
        OSError: If feature caches, checkpoints, or result files are unavailable.

    Notes:
        This entrypoint may use existing local caches and writes its historical
        result layout. Revision experiments use ``run_experiment.py`` instead.
    """
    parser = argparse.ArgumentParser(description="DINOv2 SSL Training")
    parser.add_argument(
        "--val-size",
        type=int,
        default=1000,
        help="Number of images held out for validation (from the 10k test pool; remainder is test)",
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=list(get_ablation_configs().keys()),
        help="Ablation config to run",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds to use")
    parser.add_argument(
        "--run-all", action="store_true", help="Run all ablations + multi-seed full"
    )
    parser.add_argument("--quiet", action="store_true", help="Reduce output verbosity")
    args = parser.parse_args()

    # Device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    # Load cached features
    print("Loading cached features...")
    lab = np.load(FEATURE_CACHE_DIR / "train_labeled_features.npz")
    unl = np.load(FEATURE_CACHE_DIR / "train_unlabeled_features.npz")
    tst = np.load(FEATURE_CACHE_DIR / "test_features.npz")
    X_lab, y_lab = lab["features"], lab["labels"]
    X_unlab = unl["features"]
    X_all_test, y_all_test = tst["features"], tst["labels"]

    # ── Stratified validation / test split ─────────────────────────────
    val_size = args.val_size
    rng = np.random.RandomState(0)  # fixed seed for reproducible split
    val_indices: list[int] = []
    test_indices: list[int] = []
    num_classes = len(CIFAR10_CLASSES)
    per_class = val_size // num_classes
    for c in range(num_classes):
        cls_idx = np.where(y_all_test == c)[0]
        rng.shuffle(cls_idx)
        val_indices.extend(cls_idx[:per_class])
        test_indices.extend(cls_idx[per_class:])
    val_idx = np.asarray(val_indices, dtype=np.int64)
    test_idx = np.asarray(test_indices, dtype=np.int64)
    X_val, y_val = X_all_test[val_idx], y_all_test[val_idx]
    X_test, y_test = X_all_test[test_idx], y_all_test[test_idx]
    print(f"  Labeled: {X_lab.shape}  Unlabeled: {X_unlab.shape}")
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
                tag="full",
                verbose=not args.quiet,
            )
            all_results.append(result)

        # Ablations (single seed)
        for abl_name, overrides in get_ablation_configs().items():
            if abl_name == "full":
                continue  # already done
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
                tag=ablation,
                verbose=not args.quiet,
            )
            all_results.append(result)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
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
                    "per_class_f1": per_class_f1_scores(r["report"], CIFAR10_CLASSES),
                }
                for r in runs
            ],
        }

    # Save summary JSON
    summary_path = RESULTS_DIR / "experiment_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")

    # Save training histories for figure generation
    for r in all_results:
        hist_path = RESULTS_DIR / f"history_{r['tag']}_s{r['seed']}.json"
        # Only save epoch-level scalars (not full report)
        compact = [{k: v for k, v in h.items()} for h in r["history"]]
        with open(hist_path, "w") as f:
            json.dump(compact, f)

    # Also overwrite the main training_log.txt with the full pipeline seed=42 result
    for r in all_results:
        if r["tag"] == "full" and r["seed"] == 42:
            log_path = RESULTS_DIR / "training_log.txt"
            src_path = RESULTS_DIR / "training_log_full_s42.txt"
            if src_path.exists():
                import shutil

                shutil.copy2(src_path, log_path)
                print(f"Copied full/seed=42 log → {log_path}")
            break

    return all_results


if __name__ == "__main__":
    main()
