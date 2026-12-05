# Cocoa Pod Pipeline

Image classification and evaluation utilities for cocoa pod crops.

## Setup

Use Python 3.10 or newer, then install the project and test dependencies:

```powershell
python -m pip install -e ".[test]"
```

Install the PyTorch build that matches your CPU or CUDA environment if the
default package index is not appropriate for your machine.

## Training

Run the baseline CNN or MobileNet fine-tuning entry point from the repository
root:

```powershell
python -m src.train
python -m src.finetune
```

Both use the shared training and evaluation helpers. Checkpoints record their
model architecture and class weights so evaluation can reconstruct the model
and calculate the same weighted loss.

Each training invocation also creates an MLflow run in the local
`cocoa-pod-classification` experiment. Parameters, per-epoch training and
validation metrics, validation metric reports, the selected checkpoint, and
held-out test metrics are stored locally in `mlflow.db` and `mlruns/`.
No tracking server or cloud account is needed while training.

To compare runs later, start the local MLflow UI from the repository root:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Then open `http://127.0.0.1:5000` and select the `cocoa-pod-classification`
experiment. Runs are ranked for model selection by `selection.val.macro.f1`;
test metrics are logged separately and should only be used for final
evaluation. You can override the local tracking database with the
`MLFLOW_TRACKING_URI` environment variable; when you do, pass that same URI
to the UI command's `--backend-store-uri` option.

## Tests

```powershell
python -m pytest
```