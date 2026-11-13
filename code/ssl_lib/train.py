"""Training core, ported from run_cifar10.py and parameterized.

Changes relative to the original script:
- input_dim / num_classes / paths / class names are parameters
- `train_epoch` runs a minimum number of steps per epoch so tiny label
  budgets (e.g. 40 labels) still give the EMA teacher and threshold
  schedule a meaningful number of updates; at the original budgets
  (>= min_steps full batches) the batch iteration is identical
- unlabeled batch size is decoupled from the labeled batch size
"""

import copy
import math
import os
import random
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from .metrics import classification_report_dict, f1_score, per_class_f1_scores
from .types import ExperimentResult, FloatArray, IntArray, TrainingConfig


def _atomic_torch_save(value: object, path: Path) -> None:
    """Persist a Torch object through an atomic temporary checkpoint.

    Args:
        value: Serializable model state dictionary.
        path: Final checkpoint path.

    Returns:
        ``None`` after the temporary file replaces the final path.

    Raises:
        OSError: If the checkpoint cannot be flushed or atomically replaced.

    Notes:
        The temporary lives beside its destination so ``os.replace`` remains
        atomic on the filesystem that stores experiment outputs.
    """
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class ClassifierMLP(nn.Module):
    """Four-layer trainable MLP classifier over frozen image features.

    Notes:
        The hidden dimensions and dropout rates preserve the published head
        architecture; only the input and output dimensions vary by cache.
    """

    def __init__(self, input_dim: int = 768, num_classes: int = 10) -> None:
        """Create the feature-to-classifier multilayer perceptron.

        Args:
            input_dim: Frozen feature dimension entering the first layer.
            num_classes: Number of target categories.

        Notes:
            Batch normalization and dropout retain the architecture used for
            the published hidden MLP classifier.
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
        """Apply the hidden blocks and return unnormalized class logits.

        Args:
            x: Batch shaped ``[batch, input_dim]``.

        Returns:
            Logits shaped ``[batch, num_classes]``.

        Notes:
            The final layer leaves logits unnormalized for cross-entropy loss.
        """
        # PyTorch's sequential wrapper exposes an Any-like forward result.
        return cast(torch.Tensor, self.net(x))


class LinearProbe(nn.Module):
    """Single affine classifier used by the linear-probe ablation.

    Notes:
        This ablation has no hidden layers, normalization, or dropout.
    """

    def __init__(self, input_dim: int = 768, num_classes: int = 10) -> None:
        """Create a linear map from cached features to class logits.

        Args:
            input_dim: Frozen feature dimension.
            num_classes: Number of target categories.

        Notes:
            This classifier preserves the affine-only architecture of the
            linear-probe ablation.
        """
        super().__init__()
        self.net = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Produce one logit per target category.

        Args:
            x: Feature batch shaped ``[batch, input_dim]``.

        Returns:
            Logit matrix shaped ``[batch, num_classes]``.

        Notes:
            The probe is trained on frozen embeddings without hidden layers or
            feature normalization inside the module.
        """
        # PyTorch's linear wrapper exposes an Any-like forward result.
        return cast(torch.Tensor, self.net(x))


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Update teacher parameters and running buffers from the student state.

    Args:
        ema_model: Teacher receiving the moving average in place.
        model: Current student parameters and BatchNorm buffers.
        decay: Historical weight retained in the moving average.

    Returns:
        ``None`` after mutating the teacher state.

    Notes:
        Parameters and floating buffers use EMA. BatchNorm's integer batch
        counter is copied because averaging an integer count has no meaning.
    """
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for (name, ema_b), (_, b) in zip(ema_model.named_buffers(), model.named_buffers()):
            if "num_batches_tracked" in name:
                ema_b.data.copy_(b.data)
            else:
                ema_b.data.mul_(decay).add_(b.data, alpha=1.0 - decay)


def _labeled_batches(n_lab: int, batch_size: int, steps: int) -> Iterator[NDArray[np.int64]]:
    """Yield labelled index batches over one or more random permutations.

    Args:
        n_lab: Number of labelled examples.
        batch_size: Maximum examples in each batch.
        steps: Number of batches required in this epoch.

    Yields:
        One-dimensional integer index arrays; the final slice may be shorter.

    Notes:
        When one full permutation covers the requested steps, contiguous slices
        exactly reproduce the historical batching schedule.
    """
    perm = np.random.permutation(n_lab)
    pos = 0
    for _ in range(steps):
        if pos >= n_lab:
            perm = np.random.permutation(n_lab)
            pos = 0
        yield perm[pos : pos + batch_size]
        pos += batch_size


def train_epoch(
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    X_lab: FloatArray,
    y_lab: IntArray,
    X_unlab: FloatArray | None,
    threshold: float,
    cfg: TrainingConfig,
    device: torch.device,
) -> tuple[float, float, float, int]:
    """Run all supervised and optional pseudo-labelled steps for one epoch.

    Args:
        model: Student network updated by gradient descent.
        ema_model: Frozen teacher used for pseudo-label predictions.
        optimizer: Optimizer attached to student parameters.
        criterion: Cross-entropy loss function.
        X_lab: Labelled feature matrix shaped ``[n_lab, feature_dim]``.
        y_lab: Integer labels shaped ``[n_lab]``.
        X_unlab: Optional unlabelled features shaped ``[n_unlab, feature_dim]``.
        threshold: Minimum calibrated teacher confidence for pseudo-label use.
        cfg: Validated training settings controlling loss and batch sizes.
        device: Torch device for minibatches and model state.

    Returns:
        Total loss, labelled accuracy percent, accepted pseudo-label count, and
        number of unlabelled examples considered.

    Notes:
        Teacher inference uses evaluation-mode BatchNorm statistics. Confidence
        sharpening is applied before thresholding when recipe calibration is on.
    """
    model.train()
    total_loss = 0.0
    correct = total = pseudo_total = 0
    pseudo_used = 0.0
    batch_size = cfg["batch_size"]
    n_lab = len(X_lab)

    steps = max(math.ceil(n_lab / batch_size), cfg.get("min_steps_per_epoch", 25))
    u_batch = cfg.get("unlabeled_batch_size", batch_size)

    for idx in _labeled_batches(n_lab, batch_size, steps):
        xb = torch.FloatTensor(X_lab[idx]).to(device)
        yb = torch.LongTensor(y_lab[idx]).to(device)

        logits_lab = model(xb)
        loss_sup = criterion(logits_lab, yb)

        loss_pseudo = torch.tensor(0.0, device=device)
        if cfg["lambda_u"] > 0 and X_unlab is not None:
            u_idx = np.random.choice(len(X_unlab), min(u_batch, len(X_unlab)), replace=False)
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
            teacher.train()

            pseudo_used += mask.sum().item()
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
    """Compute classification accuracy over a held-out feature matrix.

    Args:
        model: Classifier to evaluate in inference mode.
        X: Feature matrix shaped ``[n_examples, feature_dim]``.
        y: Integer labels aligned with the rows of ``X``.
        batch_size: Maximum evaluation batch size.
        device: Torch device used for evaluation.

    Returns:
        Percent of examples assigned the correct class.

    Notes:
        Gradients are disabled and the model remains in evaluation mode when
        this call returns; callers choose when to restore training mode.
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
    out_dir: Path,
    tag: str = "full",
    class_names: list[str] | None = None,
    verbose: bool = True,
) -> ExperimentResult:
    """Train one seeded recipe and evaluate the selected classifier on test data.

    Args:
        cfg: Validated training hyperparameters and model dimensions.
        seed: Random seed controlling label selection and training randomness.
        X_lab: Labelled training features shaped ``[n_lab, feature_dim]``.
        y_lab: Labels paired with the rows of ``X_lab``.
        X_unlab: Optional unlabelled training matrix for pseudo-labeling.
        X_val: Validation matrix used for checkpoint selection.
        y_val: Validation labels aligned with ``X_val``.
        X_test: Held-out test matrix used only for final reporting.
        y_test: Test labels aligned with ``X_test``.
        device: Torch device for the trainable head.
        out_dir: Directory for checkpoints and the training log.
        tag: Safe run label used in generated artifact names.
        class_names: Optional ordered class labels for per-class F1 output.
        verbose: Whether to print progress alongside the saved log.

    Returns:
        Test accuracy, validation selection metadata, timing, and training history.

    Raises:
        OSError: If logs or selected checkpoints cannot be written.

    Notes:
        Validation accuracy selects the checkpoint; test labels are not consulted
        until final evaluation. A no-selection recipe evaluates its last model.
    """
    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model: nn.Module
    if cfg.get("linear_probe", False):
        model = LinearProbe(cfg["feature_dim"], cfg["num_classes"]).to(device)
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
    checkpoint_saved = False
    epoch_times = []
    history: list[dict[str, float | int | None]] = []
    log_lines: list[str] = []

    def log(msg: str = "") -> None:
        """Append one progress message and optionally print it.

        Args:
            msg: Human-readable training progress line.

        Notes:
            Every message is retained for the per-run log even in quiet mode.
        """
        if verbose:
            print(msg)
        log_lines.append(str(msg))

    log(f"\n{'=' * 70}")
    log(f"Config: {tag}  |  Seed: {seed}  |  n_lab: {len(X_lab)}")
    log(f"{'=' * 70}")

    ckpt_path = ckpt_dir / f"best_model_{tag}_s{seed}.pth"

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        progress = (epoch - 1) / max(cfg["epochs"] - 1, 1)
        fixed_threshold = cfg.get("fixed_threshold")
        if fixed_threshold is not None:
            threshold = fixed_threshold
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
        if epoch % cfg["eval_every"] == 0 and not cfg.get("no_val_selection", False):
            eval_model = ema_model if cfg.get("use_ema", True) else model
            val_acc = evaluate(eval_model, X_val, y_val, cfg["batch_size"], device)
            if cfg.get("use_ema", True):
                student_val_acc = evaluate(model, X_val, y_val, cfg["batch_size"], device)
            if val_acc > best_acc:
                best_acc = val_acc
                best_epoch = epoch
                _atomic_torch_save(eval_model.state_dict(), ckpt_path)
                checkpoint_saved = True

        history.append(
            {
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
        )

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
    # A checkpoint may predate this run when output directories are reused.
    # Load only a checkpoint selected and written by this invocation.
    if checkpoint_saved:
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
    labels_present = sorted(set(all_true) | set(all_preds))
    names = [class_names[i] for i in labels_present] if class_names is not None else None
    report = classification_report_dict(
        all_true,
        all_preds,
        labels=labels_present,
        target_names=names,
        digits=4,
        zero_division=0,
    )

    avg_time = sum(epoch_times) / len(epoch_times)
    total_time = sum(epoch_times) / 60

    log(
        f"\n  Best val: {best_acc:.2f}% @ epoch {best_epoch}  |  "
        f"Test: {final_acc:.2f}%  |  Avg epoch: {avg_time:.1f}s  |  "
        f"Total: {total_time:.1f} min"
    )

    log_path = out_dir / f"training_log_{tag}_s{seed}.txt"
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines))

    result: ExperimentResult = {
        "tag": tag,
        "seed": seed,
        "n_labeled": int(len(X_lab)),
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "test_acc": final_acc,
        "macro_f1": f1_score(report, "macro avg"),
        "weighted_f1": f1_score(report, "weighted avg"),
        "avg_epoch_time": avg_time,
        "total_time_min": total_time,
        "history": history,
    }
    if class_names is not None and cfg["num_classes"] <= 20:
        result["per_class_f1"] = per_class_f1_scores(report, class_names)
    return result
