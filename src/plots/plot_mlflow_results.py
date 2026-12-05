from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
from mlflow import MlflowClient
import numpy as np


def _get_series(client: MlflowClient, run_id: str, key: str) -> tuple[list[int], list[float]]:
    history = client.get_metric_history(run_id, key)
    if not history:
        return [], []
    ordered = sorted(history, key=lambda m: m.step)
    return [int(m.step) for m in ordered], [float(m.value) for m in ordered]


def _load_json_artifact(client: MlflowClient, run_id: str, artifact_path: str, tmp_dir: Path) -> dict[str, Any] | None:
    try:
        local_file = Path(client.download_artifacts(run_id, artifact_path, dst_path=str(tmp_dir)))
        with local_file.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def plot_loss_and_lr_curves(
    client: MlflowClient,
    runs: list[mlflow.entities.Run],
    out_dir: Path,
    freeze_epochs: int = 2,
) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(6 * len(runs), 4.5), squeeze=False)
    for idx, run in enumerate(runs):
        ax = axes[0][idx]
        run_id = run.info.run_id
        label = run.data.tags.get("model_architecture") or run.info.run_name or run_id[:8]
        selected_epoch_str = run.data.tags.get("selected_epoch")

        tr_steps, tr_loss = _get_series(client, run_id, "train.loss")
        val_steps, val_loss = _get_series(client, run_id, "val.loss")
        lr_steps, lrs = _get_series(client, run_id, "learning_rate")

        if tr_steps:
            ax.plot(tr_steps, tr_loss, marker="o", label="train.loss")
        if val_steps:
            ax.plot(val_steps, val_loss, marker="s", label="val.loss")
            best_i = int(np.argmin(val_loss))
            ax.axvline(
                val_steps[best_i],
                linestyle="--",
                color="gray",
                alpha=0.8,
                label=f"Min val.loss (ep {val_steps[best_i]})",
            )
        if selected_epoch_str and selected_epoch_str.isdigit():
            ax.axvline(
                int(selected_epoch_str),
                linestyle=":",
                color="green",
                alpha=0.8,
                label=f"Selected ep {selected_epoch_str}",
            )
        if "mobilenet" in label.lower() and freeze_epochs > 0:
            ax.axvline(
                freeze_epochs + 0.5,
                linestyle="-.",
                color="purple",
                alpha=0.6,
                label=f"Unfreeze after ep {freeze_epochs}",
            )

        ax.set_title(f"Loss Curve — {label}")
        ax.set_xlabel("Epoch (step)")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

        if lr_steps and lrs:
            ax_lr = ax.twinx()
            ax_lr.step(lr_steps, lrs, where="post", linestyle=":", alpha=0.45, color="tab:red", label="lr")
            ax_lr.set_ylabel("Learning Rate", fontsize=8)
            ax_lr.tick_params(axis="y", labelsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "loss_curves.png", dpi=200)
    plt.close(fig)


def plot_val_trajectories(client: MlflowClient, runs: list[mlflow.entities.Run], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for run in runs:
        run_id = run.info.run_id
        label = run.data.tags.get("model_architecture") or run.info.run_name or run_id[:8]

        f1_steps, f1_vals = _get_series(client, run_id, "val.macro_f1")
        acc_steps, acc_vals = _get_series(client, run_id, "val.accuracy")
        if not acc_steps:
            acc_steps, acc_vals = _get_series(client, run_id, "val.acc")

        if f1_steps:
            ax1.plot(f1_steps, f1_vals, marker="o", label=label)
        if acc_steps:
            ax2.plot(acc_steps, acc_vals, marker="o", label=label)

    ax1.set_title("Validation Macro F1 Across Epochs")
    ax1.set_xlabel("Epoch (step)")
    ax1.set_ylabel("Macro F1")
    ax1.grid(True, alpha=0.25)
    ax1.legend()

    ax2.set_title("Validation Accuracy Across Epochs")
    ax2.set_xlabel("Epoch (step)")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "val_trajectories.png", dpi=200)
    plt.close(fig)


def plot_val_vs_test_f1(runs: list[mlflow.entities.Run], out_dir: Path) -> None:
    labels: list[str] = []
    val_f1s: list[float] = []
    test_f1s: list[float] = []

    for run in runs:
        m = run.data.metrics
        if "selection.val.macro_f1" in m and "test.macro_f1" in m:
            labels.append(run.data.tags.get("model_architecture") or run.info.run_name or run.info.run_id[:8])
            val_f1s.append(float(m["selection.val.macro_f1"]))
            test_f1s.append(float(m["test.macro_f1"]))

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars_val = ax.bar(x - width / 2, val_f1s, width, label="Selected Val Macro F1")
    bars_test = ax.bar(x + width / 2, test_f1s, width, label="Held-Out Test Macro F1")

    for b in list(bars_val) + list(bars_test):
        h = b.get_height()
        ax.annotate(f"{h:.4f}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro F1")
    ax.set_title("Validation vs. Test Macro F1 by Model")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_dir / "val_vs_test_macro_f1.png", dpi=200)
    plt.close(fig)


def plot_test_confusion_matrices(
    client: MlflowClient,
    runs: list[mlflow.entities.Run],
    out_dir: Path,
    tmp_dir: Path,
) -> None:
    items: list[tuple[str, np.ndarray, list[str]]] = []
    for run in runs:
        test_json = _load_json_artifact(client, run.info.run_id, "metrics/test.json", tmp_dir)
        if test_json and "confusion_matrix" in test_json:
            cm = np.asarray(test_json["confusion_matrix"], dtype=np.float32)
            classes = test_json.get("classes") or [f"class_{i}" for i in range(cm.shape[0])]
            label = run.data.tags.get("model_architecture") or run.info.run_name or run.info.run_id[:8]
            items.append((label, cm, classes))

    if not items:
        return

    fig, axes = plt.subplots(1, len(items), figsize=(5.2 * len(items), 4.5), squeeze=False)
    for idx, (label, cm, classes) in enumerate(items):
        ax = axes[0][idx]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"Test Confusion Matrix — {label}")
        ax.set_xticks(np.arange(len(classes)))
        ax.set_yticks(np.arange(len(classes)))
        ax.set_xticklabels(classes, rotation=20, ha="right", fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

        thresh = cm.max() / 2.0 if cm.size else 0.0
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = int(cm[r, c])
                ax.text(c, r, str(val), ha="center", va="center",
                        color="white" if cm[r, c] > thresh else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_dir / "test_confusion_matrices.png", dpi=200)
    plt.close(fig)


def plot_per_class_test_metrics(
    client: MlflowClient,
    runs: list[mlflow.entities.Run],
    out_dir: Path,
    tmp_dir: Path,
) -> None:
    parsed: list[tuple[str, dict[str, dict[str, float]]]] = []
    for run in runs:
        test_json = _load_json_artifact(client, run.info.run_id, "metrics/test.json", tmp_dir)
        if test_json and "per_class" in test_json:
            label = run.data.tags.get("model_architecture") or run.info.run_name or run.info.run_id[:8]
            parsed.append((label, test_json["per_class"]))

    if not parsed:
        return

    classes = list(next(iter(parsed[0][1].items()))[0] for _ in [0])
    classes = list(parsed[0][1].keys())
    metric_names = ["precision", "recall", "f1"]

    fig, axes = plt.subplots(1, len(parsed), figsize=(5.8 * len(parsed), 4.5), squeeze=False)
    for idx, (label, per_class) in enumerate(parsed):
        ax = axes[0][idx]
        x = np.arange(len(classes))
        w = 0.25
        for m_i, m_name in enumerate(metric_names):
            vals = [float(per_class[c].get(m_name, 0.0)) for c in classes]
            ax.bar(x + (m_i - 1) * w, vals, w, label=m_name)
        ax.set_title(f"Test Per-Class Scores — {label}")
        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=15, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "test_per_class_metrics.png", dpi=200)
    plt.close(fig)


def main() -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    experiment_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "cocoa-pod-classification")

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        raise RuntimeError(f"Experiment '{experiment_name}' not found at '{tracking_uri}'.")

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["attributes.start_time ASC"],
    )
    if not runs:
        raise RuntimeError(f"No runs found in experiment '{experiment_name}'.")

    out_dir = Path("docs/images")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("data/interim/_mlflow_artifacts_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    plot_loss_and_lr_curves(client, runs, out_dir)
    plot_val_trajectories(client, runs, out_dir)
    plot_val_vs_test_f1(runs, out_dir)
    plot_test_confusion_matrices(client, runs, out_dir, tmp_dir)
    plot_per_class_test_metrics(client, runs, out_dir, tmp_dir)

    print(f"Saved plots to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
