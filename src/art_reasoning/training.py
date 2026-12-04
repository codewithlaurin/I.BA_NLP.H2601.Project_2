"""Seeding, one training or evaluation epoch, and atomic checkpoint saving.

Adapted from Project 1 (codewithlaurin/I.BA_NLP.H2601, commit 2dd80d9), keeping only what
Project 2 uses. run_epoch lost its input_builder argument, which only the Project 1 embedding
classifier needed; the computation is unchanged.
"""

from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def seed_everything(seed: int) -> None:
    """Reuse initialization and shuffle seeds across learning-rate trials."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
    gradient_clip_norm: float | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> dict:
    """Return example-weighted loss, accuracy, and count; update only in training.

    Logits have shape (B, 2); integer labels have shape (B,) with values 0/1.
    CrossEntropyLoss receives raw logits, with no preceding softmax or sigmoid.
    An optional scheduler is stepped once after every optimizer step.
    """
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    loss_sum = correct = examples = 0
    gradient_norm_sum = gradient_norm_max = 0.0
    gradient_steps = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = criterion(logits, batch.labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss; check inputs and learning rate")
            if training:
                loss.backward()
                if gradient_clip_norm is not None:
                    norm = nn.utils.clip_grad_norm_(
                        model.parameters(), gradient_clip_norm, error_if_nonfinite=True
                    ).item()
                    gradient_norm_sum += norm
                    gradient_norm_max = max(gradient_norm_max, norm)
                    gradient_steps += 1
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            count = batch.labels.numel()
            loss_sum += loss.detach().item() * count
            correct += (logits.detach().argmax(dim=-1) == batch.labels).sum().item()
            examples += count
    if not examples:
        raise ValueError("Cannot run an epoch on an empty split")
    metrics = {"loss": loss_sum / examples, "accuracy": correct / examples, "examples": examples}
    if gradient_steps:
        metrics.update(
            gradient_norm_mean=gradient_norm_sum / gradient_steps,
            gradient_norm_max=gradient_norm_max,
        )
    return metrics


def _save_checkpoint(payload: dict, path: Path) -> None:
    """Replace a completed checkpoint atomically, retaining the previous on failure."""
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
