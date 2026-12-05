from pathlib import Path
from typing import Any, Optional
import torch
import torch.nn as nn

from src.data.dataset import TransformConfig, create_cocoa_dataloaders
from src.evaluate import evaluate_loader
from src.experiment_tracking import (
    log_epoch_metrics,
    log_selected_model,
    tracked_training,
)
from src.models.baseline import BaseCocoaCNN
from src.training import (
    CheckpointRecord,
    checkpoint_manifest,
    compute_class_weights,
    train_one_epoch,
    update_top_k_checkpoints,
)


@tracked_training("base_cnn")
def train_and_evaluate(
    processed_dir: Path | str = Path("data/processed"),
    checkpoint_dir: Path | str = Path("checkpoints/base_cnn"),
    epochs: int = 10,
    batch_size: int = 32,
    img_size: int = 224,
    lr: float = 1e-3,
    lr_factor: float = 0.5,
    lr_patience: int = 2,
    min_lr: float = 1e-6,
    weight_power: float = 0.5,
    num_workers: int = 0,
    top_k: int = 2,
    resume_from: Optional[Path | str] = None,
) -> None:
    device = torch.device("cpu")
    ckpt_root = Path(checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    cfg = TransformConfig(img_size=img_size)
    loaders, class_to_idx = create_cocoa_dataloaders(
        processed_dir=processed_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        transform_cfg=cfg,
        include_test=True,
    )
    model = BaseCocoaCNN(num_classes=len(class_to_idx)).to(device)
    train_targets = loaders["train"].dataset.targets
    class_weights = compute_class_weights(
        targets=train_targets,
        num_classes=len(class_to_idx),
        device=device,
        power=weight_power,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=lr_factor,
        patience=lr_patience,
        min_lr=min_lr,
    )

    start_epoch = 1
    top_checkpoints: list[CheckpointRecord] = []

    if resume_from is not None:
        ckpt_path = Path(resume_from)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        if ckpt.get("class_to_idx") and ckpt["class_to_idx"] != class_to_idx:
            raise ValueError(
                f"Checkpoint class_to_idx {ckpt['class_to_idx']} does not match current {class_to_idx}"
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt and ckpt["scheduler_state_dict"] is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        for item in ckpt.get("top_checkpoints", []):
            rec_path = Path(item["path"])
            if rec_path.exists():
                top_checkpoints.append(
                    CheckpointRecord(
                        epoch=int(item["epoch"]),
                        macro_f1=float(item["macro_f1"]),
                        val_loss=float(item["val_loss"]),
                        val_acc=float(item["val_acc"]),
                        path=rec_path,
                    )
                )
        print(
            f"Resumed from {ckpt_path} -> starting at epoch {start_epoch} "
            f"(target epoch {epochs}, current lr: {optimizer.param_groups[0]['lr']:.2e})"
        )

    if start_epoch > epochs:
        print(f"start_epoch ({start_epoch}) is already greater than epochs ({epochs}); nothing to run.")
        return

    val_metrics = evaluate_loader(
        model=model,
        loader=loaders["val"],
        criterion=criterion,
        device=device,
        class_to_idx=class_to_idx,
    )

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            epochs=epochs,
        )
        val_metrics = evaluate_loader(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            class_to_idx=class_to_idx,
        )

        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics["macro_f1"])
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr < prev_lr:
            print(f"LR reduced: {prev_lr:.2e} -> {new_lr:.2e} (macro_f1 plateau)")
        log_epoch_metrics(epoch, train_loss, val_metrics, new_lr)

        recalls = val_metrics["recalls"]
        healthy_rec = recalls.get("healthy", 0.0)
        borer_rec = recalls.get("pod borer", 0.0)
        rot_rec = recalls.get("black pod rot", 0.0)

        print(
            f"Summary Epoch {epoch:02d}/{epochs:02d} -> "
            f"train_loss: {train_loss:.4f} | val_loss: {val_metrics['loss']:.4f} | "
            f"val_acc: {val_metrics['acc']:.4f} | macro_f1: {val_metrics['macro_f1']:.4f} | "
            f"lr: {new_lr:.2e} | "
            f"rec[healthy={healthy_rec:.3f}, borer={borer_rec:.3f}, rot={rot_rec:.3f}]"
        )

        ckpt_file = ckpt_root / f"ckpt_ep{epoch:02d}_f1_{val_metrics['macro_f1']:.4f}.pt"
        candidate = CheckpointRecord(
            epoch=epoch,
            macro_f1=val_metrics["macro_f1"],
            val_loss=val_metrics["loss"],
            val_acc=val_metrics["acc"],
            path=ckpt_file,
        )

        payload = {
            "epoch": epoch,
            "arch": "base_cnn",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "class_to_idx": class_to_idx,
            "class_weights": class_weights.cpu().tolist(),
            "weight_power": weight_power,
            "val_metrics": val_metrics,
            "top_checkpoints": checkpoint_manifest(top_checkpoints),
        }

        top_checkpoints = update_top_k_checkpoints(
            top_k=top_checkpoints,
            candidate=candidate,
            checkpoint_payload=payload,
            max_keep=top_k,
        )
        updated_manifest = checkpoint_manifest(top_checkpoints)
        for r in top_checkpoints:
            if r.path.exists():
                existing = torch.load(r.path, map_location=device)
                existing["top_checkpoints"] = updated_manifest
                torch.save(existing, r.path)

        kept_str = ", ".join(
            f"ep{r.epoch:02d}(f1={r.macro_f1:.4f}, h={recalls.get('healthy', 0.0):.2f}, b={recalls.get('pod borer', 0.0):.2f})"
            if r.epoch == epoch
            else f"ep{r.epoch:02d}(f1={r.macro_f1:.4f})"
            for r in top_checkpoints
        )
        print(f"Top-{top_k} checkpoints kept: [{kept_str}]")

    if "test" in loaders and top_checkpoints:
        best_rec = top_checkpoints[0]
        best_ckpt = torch.load(best_rec.path, map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_metrics = evaluate_loader(
            model=model,
            loader=loaders["test"],
            criterion=criterion,
            device=device,
            class_to_idx=class_to_idx,
        )
        log_selected_model(
            checkpoint_path=best_rec.path,
            epoch=best_rec.epoch,
            validation_metrics=best_ckpt["val_metrics"],
            test_metrics=test_metrics,
            class_to_idx=class_to_idx,
        )
        t_rec = test_metrics["recalls"]
        print(
            f"Held-out TEST (best ep{best_rec.epoch:02d}) -> "
            f"test_loss: {test_metrics['loss']:.4f} | test_acc: {test_metrics['acc']:.4f} | "
            f"macro_f1: {test_metrics['macro_f1']:.4f} | "
            f"rec[healthy={t_rec.get('healthy', 0.0):.3f}, borer={t_rec.get('pod borer', 0.0):.3f}, rot={t_rec.get('black pod rot', 0.0):.3f}]"
        )


if __name__ == "__main__":
    train_and_evaluate(
        processed_dir="data/processed",
        checkpoint_dir="checkpoints/base_cnn",
        epochs=11,
        batch_size=32,
        img_size=224,
        lr=1e-3,
        lr_factor=0.5,
        lr_patience=2,
        min_lr=1e-6,
        weight_power=0.5,
        num_workers=0,
        top_k=2,
        resume_from=None,
    )