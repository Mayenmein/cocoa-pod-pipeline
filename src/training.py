from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm


@dataclass
class CheckpointRecord:
    epoch: int
    macro_f1: float
    val_loss: float
    val_acc: float
    path: Path

    def sort_key(self) -> tuple[float, float, float, int]:
        return (self.macro_f1, -self.val_loss, self.val_acc, self.epoch)


def compute_class_weights(
    targets: list[int],
    num_classes: int,
    device: torch.device,
    power: float = 0.5,
) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights from training targets."""
    counts = torch.bincount(
        torch.tensor(targets, dtype=torch.long),
        minlength=num_classes,
    ).float()
    if (counts == 0).any():
        raise ValueError(f"Zero training samples in class counts: {counts.tolist()}")

    total = counts.sum()
    weights = (total / (num_classes * counts)) ** power
    weights = weights / weights.mean()
    return weights.to(device)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    epochs: int,
) -> float:
    model.train()
    running_loss = 0.0
    seen = 0
    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch:02d}/{epochs:02d}",
        unit="batch",
    )

    for images, targets in pbar:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        seen += batch_size
        pbar.set_postfix(
            train_loss=f"{running_loss / max(seen, 1):.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.1e}",
        )

    return running_loss / max(seen, 1)


def update_top_k_checkpoints(
    top_k: list[CheckpointRecord],
    candidate: CheckpointRecord,
    checkpoint_payload: dict[str, Any],
    max_keep: int = 2,
) -> list[CheckpointRecord]:
    """Keep up to max_keep best checkpoints by macro F1 and delete evicted files."""
    combined = sorted(top_k + [candidate], key=lambda rec: rec.sort_key(), reverse=True)
    kept = combined[:max_keep]
    evicted = combined[max_keep:]

    kept_paths = {rec.path.resolve() for rec in kept}
    if candidate.path.resolve() in kept_paths:
        candidate.path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint_payload, candidate.path)

    for old_rec in evicted:
        if old_rec.path.resolve() not in kept_paths and old_rec.path.exists():
            old_rec.path.unlink()

    return kept


def checkpoint_manifest(records: list[CheckpointRecord]) -> list[dict[str, Any]]:
    return [
        {
            "epoch": record.epoch,
            "macro_f1": record.macro_f1,
            "val_loss": record.val_loss,
            "val_acc": record.val_acc,
            "path": str(record.path),
        }
        for record in records
    ]
