from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from src.data.dataset import TransformConfig, create_cocoa_dataloaders
from src.models.baseline import BaseCocoaCNN
from src.models.mobilenet import build_mobilenet_v3_large, build_mobilenet_v3_small
from src.training import compute_class_weights


def compute_detailed_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_to_idx: dict[str, int],
) -> dict[str, Any]:
    """Compute multiclass metrics and confusion matrix using TorchMetrics."""
    num_classes = len(class_to_idx)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    ordered_classes = [idx_to_class[i] for i in range(num_classes)]

    true_t = torch.tensor(y_true, dtype=torch.long)
    pred_t = torch.tensor(y_pred, dtype=torch.long)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must contain the same number of samples.")

    metrics = MetricCollection(
        {
            "accuracy": MulticlassAccuracy(num_classes=num_classes, average="micro"),
            "weighted_precision": MulticlassPrecision(
                num_classes=num_classes, average="weighted", zero_division=0
            ),
            "weighted_recall": MulticlassRecall(
                num_classes=num_classes, average="weighted", zero_division=0
            ),
            "weighted_f1": MulticlassF1Score(
                num_classes=num_classes, average="weighted", zero_division=0
            ),
            "micro_precision": MulticlassPrecision(
                num_classes=num_classes, average="micro", zero_division=0
            ),
            "micro_recall": MulticlassRecall(
                num_classes=num_classes, average="micro", zero_division=0
            ),
            "micro_f1": MulticlassF1Score(
                num_classes=num_classes, average="micro", zero_division=0
            ),
            "class_precision": MulticlassPrecision(
                num_classes=num_classes, average="none", zero_division=0
            ),
            "class_recall": MulticlassRecall(
                num_classes=num_classes, average="none", zero_division=0
            ),
            "class_f1": MulticlassF1Score(
                num_classes=num_classes, average="none", zero_division=0
            ),
            "confusion_matrix": MulticlassConfusionMatrix(num_classes=num_classes),
        }
    )
    values = metrics(pred_t, true_t) if y_true else None

    if values is None:
        accuracy = micro_precision = micro_recall = micro_f1 = 0.0
        weighted_precision = weighted_recall = weighted_f1 = 0.0
        class_precisions = class_recalls = class_f1s = [0.0] * num_classes
        cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    else:
        accuracy = float(values["accuracy"].item())
        weighted_precision = float(values["weighted_precision"].item())
        weighted_recall = float(values["weighted_recall"].item())
        weighted_f1 = float(values["weighted_f1"].item())
        micro_precision = float(values["micro_precision"].item())
        micro_recall = float(values["micro_recall"].item())
        micro_f1 = float(values["micro_f1"].item())
        class_precisions = values["class_precision"].tolist()
        class_recalls = values["class_recall"].tolist()
        class_f1s = values["class_f1"].tolist()
        cm = values["confusion_matrix"]

    macro_precision = sum(class_precisions) / num_classes if num_classes else 0.0
    macro_recall = sum(class_recalls) / num_classes if num_classes else 0.0
    macro_f1 = sum(class_f1s) / num_classes if num_classes else 0.0

    total_samples = int(cm.sum().item())
    per_class: dict[str, dict[str, Any]] = {}
    for c, cname in enumerate(ordered_classes):
        tp = int(cm[c, c].item())
        fp = int(cm[:, c].sum().item() - tp)
        fn = int(cm[c, :].sum().item() - tp)
        per_class[cname] = {
            "precision": float(class_precisions[c]),
            "recall": float(class_recalls[c]),
            "f1": float(class_f1s[c]),
            "support": int(cm[c, :].sum().item()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "num_samples": total_samples,
        "accuracy": accuracy,
        "micro": {
            "precision": micro_precision,
            "recall": micro_recall,
            "f1": micro_f1,
        },
        "macro": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
        },
        "weighted": {
            "precision": weighted_precision,
            "recall": weighted_recall,
            "f1": weighted_f1,
        },
        "per_class": per_class,
        "classes": ordered_classes,
        "confusion_matrix_tensor": cm,
        "confusion_matrix": cm.tolist(),
        "acc": accuracy,
        "macro_f1": macro_f1,
        "recalls": {name: stats["recall"] for name, stats in per_class.items()},
    }


def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_to_idx: dict[str, int],
) -> dict[str, Any]:
    """Evaluate a model on a single DataLoader and return all metrics and predictions."""
    model.eval()
    running_loss = 0.0
    total_seen = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            loss = criterion(logits, targets)

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            total_seen += bs

            preds = logits.argmax(dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    report = compute_detailed_metrics(y_true, y_pred, class_to_idx)
    report["loss"] = running_loss / total_seen if total_seen else 0.0
    report["y_true"] = y_true
    report["y_pred"] = y_pred
    return report


def load_model_from_checkpoint(
    checkpoint_path: Path | str,
    class_to_idx: dict[str, int],
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate the checkpoint architecture and load weights from a .pt checkpoint."""
    dev = torch.device(device)
    ckpt_file = Path(checkpoint_path)
    ckpt = torch.load(ckpt_file, map_location=dev)

    checkpoint = ckpt if isinstance(ckpt, dict) else {}
    resolved_mapping = checkpoint.get("class_to_idx") or class_to_idx
    if resolved_mapping != class_to_idx:
        raise ValueError(
            f"Checkpoint class_to_idx {resolved_mapping} does not match dataset {class_to_idx}"
        )

    arch = checkpoint.get("arch", "base_cnn")
    if arch == "base_cnn":
        model = BaseCocoaCNN(num_classes=len(class_to_idx))
    elif arch == "mobilenet_v3_small":
        model = build_mobilenet_v3_small(num_classes=len(class_to_idx), pretrained=False)
    elif arch == "mobilenet_v3_large":
        model = build_mobilenet_v3_large(num_classes=len(class_to_idx), pretrained=False)
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {arch}")

    state_dict = checkpoint.get("model_state_dict", ckpt)
    model = model.to(dev)
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint


def evaluate_checkpoint_splits(
    checkpoint_path: Path | str,
    processed_dir: Path | str = Path("data/processed"),
    splits: tuple[str, ...] = ("val", "test"),
    batch_size: int = 32,
    img_size: int = 224,
    weight_power: float = 0.5,
    num_workers: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint and return structured metric dictionaries for requested splits."""
    dev = torch.device(device)
    cfg = TransformConfig(img_size=img_size)
    loaders, class_to_idx = create_cocoa_dataloaders(
        processed_dir=processed_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        transform_cfg=cfg,
        include_test=("test" in splits),
    )

    model, ckpt = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        class_to_idx=class_to_idx,
        device=dev,
    )

    saved_weights = ckpt.get("class_weights")
    if saved_weights is not None:
        class_weights = torch.as_tensor(saved_weights, dtype=torch.float32, device=dev)
    else:
        train_targets = loaders["train"].dataset.targets
        class_weights = compute_class_weights(
            targets=train_targets,
            num_classes=len(class_to_idx),
            device=dev,
            power=weight_power,
        )
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    split_results: dict[str, Any] = {}
    for split in splits:
        if split not in loaders:
            raise KeyError(f"Split '{split}' not available in dataloaders: {list(loaders.keys())}")
        split_results[split] = evaluate_loader(
            model=model,
            loader=loaders[split],
            criterion=criterion,
            device=dev,
            class_to_idx=class_to_idx,
        )

    return {
        "checkpoint_path": str(checkpoint_path),
        "saved_epoch": ckpt.get("epoch"),
        "class_to_idx": class_to_idx,
        "weight_power": ckpt.get("weight_power", weight_power),
        "splits": split_results,
    }


def metrics_to_flat_rows(eval_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten split metrics into rows ready for pandas.DataFrame(...) in a notebook."""
    ckpt_name = Path(eval_bundle["checkpoint_path"]).name
    saved_epoch = eval_bundle.get("saved_epoch")
    rows: list[dict[str, Any]] = []

    for split_name, m in eval_bundle["splits"].items():
        row: dict[str, Any] = {
            "checkpoint": ckpt_name,
            "epoch": saved_epoch,
            "split": split_name,
            "samples": m["num_samples"],
            "loss": m["loss"],
            "accuracy": m["accuracy"],
            "macro_precision": m["macro"]["precision"],
            "macro_recall": m["macro"]["recall"],
            "macro_f1": m["macro"]["f1"],
            "weighted_precision": m["weighted"]["precision"],
            "weighted_recall": m["weighted"]["recall"],
            "weighted_f1": m["weighted"]["f1"],
            "micro_precision": m["micro"]["precision"],
            "micro_recall": m["micro"]["recall"],
            "micro_f1": m["micro"]["f1"],
        }
        for cname, cstats in m["per_class"].items():
            row[f"recall_{cname}"] = cstats["recall"]
            row[f"precision_{cname}"] = cstats["precision"]
            row[f"f1_{cname}"] = cstats["f1"]
        rows.append(row)

    return rows