import json

import mlflow

from src.experiment_tracking import (
    log_epoch_metrics,
    log_selected_model,
    tracked_training,
)


def test_training_run_logs_metrics_and_selected_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    database_path = (tmp_path / "tracking.db").as_posix()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database_path}")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "tracking-test")
    checkpoint_path = tmp_path / "selected.pt"
    checkpoint_path.write_bytes(b"checkpoint")

    @tracked_training("test_model")
    def run_training():
        validation_metrics = {
            "loss": 0.3,
            "macro": {"f1": 0.8},
            "per_class": {"healthy": {"recall": 0.9}},
            "confusion_matrix": [[9, 1], [2, 8]],
            "y_true": [0, 0, 1],
            "y_pred": [0, 1, 1],
        }
        log_epoch_metrics(1, 0.5, validation_metrics, 0.001)
        log_selected_model(
            checkpoint_path=checkpoint_path,
            epoch=1,
            validation_metrics=validation_metrics,
            test_metrics={"loss": 0.4, "macro": {"f1": 0.75}},
            class_to_idx={"healthy": 0, "diseased": 1},
        )

    run_training()

    experiment = mlflow.get_experiment_by_name("tracking-test")
    assert experiment is not None
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) == 1
    run_id = runs.iloc[0]["run_id"]
    run = mlflow.get_run(run_id)
    assert run.data.metrics["val.macro.f1"] == 0.8
    assert run.data.metrics["selection.val.macro.f1"] == 0.8
    assert run.data.metrics["test.macro.f1"] == 0.75
    assert run.data.tags["selected_epoch"] == "1"

    artifact_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="metrics/validation_epoch_001.json",
    )
    with open(artifact_path, encoding="utf-8") as metrics_file:
        artifact_metrics = json.load(metrics_file)
    assert artifact_metrics["validation"]["confusion_matrix"] == [[9, 1], [2, 8]]
    assert "y_true" not in artifact_metrics["validation"]
