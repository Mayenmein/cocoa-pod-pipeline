# Cocoa Pod Image Classification

An image-classification pipeline for classifying cropped cocoa pods as
**healthy**, **pod borer**, or **black pod rot**. The project includes crop
preparation utilities, a custom CNN baseline, MobileNetV3 fine-tuning,
evaluation metrics, and local MLflow experiment tracking.

## Project Overview

### Objective

Train and evaluate image classifiers on labeled cocoa pod crops, and compare
experiments reproducibly. The project is motivated by the need for accessible
screening of cocoa pod disease and pest damage; see the
[problem statement](docs/problem_statement.md).

### Intended Use

This repository is for research, experimentation, and model evaluation. Model
predictions are not a substitute for expert agricultural inspection or
diagnosis.

### Current Status

The training and evaluation workflow is implemented. Reported benchmark
results are summarized below and documented in
[Experiment Results](docs/results.md).

## Problem Definition

### Task and Classes

This is a three-class image-classification task at the **crop** level:

- `healthy`
- `pod borer`
- `black pod rot`

The model predicts one class for each input crop; this project does not perform
object detection on a full-size field image.

### Scope and Assumptions

The training code expects each crop to have one class label and expects the
train, validation, and test splits to use the same class-to-index mapping.

## Dataset

### Data Sources and Provenance

The repository expects source images and COCO-style annotation JSON files under
`data/raw/`. The project data card describes dataset provenance, annotation and
crop-labeling processes, and known limitations: [Data Card](docs/datacard.md).
Verify source licensing and usage restrictions before redistributing data.

### Dataset Structure

Training reads image crops arranged in class-named directories using the
`ImageFolder` layout:

```text
data/
├── raw/
│   ├── train/
│   │   ├── COCO_train.json
│   │   └── <source images>
│   └── val/
│       ├── COCO_val.json
│       └── <source images>
├── interim/
│   └── <generated crops and metadata>
└── processed/
    ├── train/
    │   ├── healthy/
    │   ├── pod borer/
    │   └── black pod rot/
    ├── val/
    │   └── <same class folders>
    └── test/
        └── <same class folders>
```

The cleaning utilities crop annotated bounding boxes and save crop metadata.
The split utility copies crops into class folders and creates validation and
test subsets from validation metadata. It uses `random_state=42` and stratifies
when there are enough examples per class. The current split is performed on
crop rows, not grouped by source image; crops from one source image can
therefore cross between validation and test. Treat current scores as
potentially optimistic until splits are made at the source-image (or stronger
farm/session) level.

### Class Distribution

The split utility prints crop counts for each class and split. Train and
validation counts are not included in the checked-in results; do not infer
their class distribution from the overall dataset size.

The reported test evaluation contains 464 crops:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| healthy | Not reported | Not reported | 239 |
| pod borer | Not reported | Not reported | 38 |
| black pod rot | Not reported | Not reported | 193 |

### Train, Validation, and Test Splits

- **Train** is used to fit model weights.
- **Validation** is used during training for checkpoint ranking and learning
  rate scheduling.
- **Test** is held out for final evaluation and must not be used to select
  hyperparameters or the winning model.

The current validation-to-test split does not group by source image. Document
split sizes and grouping strategy (for example, by source image, farm, or
collection session) with future results, and group before splitting where
possible to reduce leakage.

### Data Cleaning and Preprocessing

The crop utility reads COCO-style bounding boxes, applies padding around each
crop, and writes crop metadata. Training resizes images to `224 × 224` by
default, applies augmentation to training images only, and normalizes with
ImageNet mean and standard deviation. Validation and test images are resized
and normalized without random augmentation.

## Methodology

### Image Preprocessing and Augmentation

Training augmentation currently includes horizontal flips, small rotations,
and color jitter. Validation and test transforms are deterministic.

The optional crop audit in `src/cleaning/inspect_files.py` checks image
integrity and quality, flags exact and near-duplicates, and can remove invalid
crops and extra byte-identical copies. It retains perceptual near-duplicates,
so it does not by itself guarantee split independence.

### Models

- **Base Cocoa CNN**: custom convolutional neural network used as a baseline.
- **MobileNetV3-Small**: torchvision model fine-tuned with a replaceable
  classification head.
- **MobileNetV3-Large**: torchvision model fine-tuned with a replaceable
  classification head.

The MobileNet workflows use pretrained ImageNet weights by default. The
corresponding weights must be available locally for offline training.

### Training Procedure

The training workflows use AdamW, weighted cross-entropy, and a
`ReduceLROnPlateau` scheduler driven by validation macro F1. MobileNet
fine-tuning starts with a frozen backbone and can unfreeze selected feature
blocks.

### Class Imbalance Handling

Class weights are computed from training-set label counts using a configurable
inverse-frequency power. Only training labels are used to compute these
weights.

### Model Selection Criteria

Within a training run, checkpoints are ranked by validation macro F1, then by
lower validation loss, higher validation accuracy, and later epoch. The top
checkpoints are retained according to the configured `top_k`.

When comparing separate MLflow runs, use validation metrics and ensure the
dataset split and evaluation procedure are comparable. Do not select a model
based on test performance.

## Evaluation

### Metrics

Evaluation reports accuracy, macro/micro/weighted precision, recall and F1,
per-class precision/recall/F1 and support, and a confusion matrix. Macro F1 is
the primary checkpoint-selection metric because it weights each class equally.

### Validation Results

Reported validation and held-out test results are summarized below. Full
training-curve and per-class analyses are in
[Experiment Results](docs/results.md).

### Held-Out Test Results

The reported test results cover 464 crops (239 healthy, 193 black pod rot, and
38 pod borer). The table records the selected validation macro F1 and test
macro F1; because the current validation/test split is crop-row based, read
these scores with the leakage caveat above.

### Per-Class Performance and Confusion Matrix

Per-class precision, recall and F1, plus confusion matrices, are reported in
[Experiment Results](docs/results.md). Pod borer has the smallest test support
(38 crops), so its scores are less certain than scores for the larger classes.

### Limitations and Error Analysis

Reported errors and class-specific failure patterns are discussed in
[Experiment Results](docs/results.md). Consider image quality issues and
mismatch between the evaluation data and intended real-world use when
interpreting performance.

## Reproducibility

### Requirements

- Python 3.10 or newer
- PyTorch and torchvision builds compatible with your operating system and
  hardware
- Processed crop data in the expected directory structure

### Installation

From the repository root:

```powershell
python -m pip install -e ".[test]"
```

If needed, install a PyTorch build suitable for your CPU/CUDA setup. The
training entry points currently set the device to CPU.

### Configuration

Training functions expose parameters such as epochs, batch size, image size,
learning rate, class-weight power, checkpoint directory, and resume checkpoint.
Edit the arguments in the relevant module's `__main__` block or call its
training function from Python.

### Random Seeds and Hardware

The validation-to-test split utility uses seed `42`. Document any training
seeds, hardware, and software versions used for a reported experiment. The
training workflows do not currently expose a single global seed setting.

### Running Tests

```powershell
python -m pytest
```

## Usage

Run commands from the repository root and prepare `data/processed/` first.

### Training the Baseline Model

```powershell
python -m src.train
```

### Fine-Tuning MobileNet

```powershell
python -m src.finetune
python -m src.finetune_mobilenet_v3_large
```

Each workflow saves checkpoints under its configured directory in
`checkpoints/`.

### Evaluating a Checkpoint

The evaluation helpers can evaluate a checkpoint on validation and test splits:

```python
from src.evaluate import evaluate_checkpoint_splits, metrics_to_flat_rows

results = evaluate_checkpoint_splits(
    checkpoint_path="checkpoints/base_cnn/<checkpoint-file>.pt",
    splits=("val", "test"),
)
rows = metrics_to_flat_rows(results)
print(rows)
```

Use the test split only for the final evaluation of a selected model.

### Loading a Trained Model for Inference

Use `load_model_from_checkpoint` from `src.evaluate` with the class mapping
from the dataset. Checkpoint loading validates that the checkpoint's class
mapping matches the supplied mapping.

## Experiment Tracking

### Local MLflow Setup

Training invocations automatically create runs in the local
`cocoa-pod-classification` experiment. MLflow records training parameters,
per-epoch training and validation metrics, validation reports, the selected
checkpoint, and final test metrics. By default, tracking data is stored in
`mlflow.db` and `mlruns/`; these local files are ignored by Git.

### Comparing Runs

Start the local UI from the repository root:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` and select the `cocoa-pod-classification`
experiment. Compare runs using validation metrics, especially
`selection.val.macro.f1`. Test metrics are logged for reporting, not model
selection.

To use a different local or remote tracking store, set `MLFLOW_TRACKING_URI`
before training and pass the same URI to the UI command's
`--backend-store-uri` option. Pretrained model weights must also be cached
locally if training without internet access.

### Generating Comparison Figures

After logging runs to the configured experiment, generate comparison plots
with:

```powershell
python -m src.plots.plot_mlflow_results
```

The script writes figures to `docs/images/`. It uses
`MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME` when set.

## Project Structure

```text
.
├── configs/                 # Pipeline configuration
├── data/                    # Raw, interim, and processed data
├── docs/                    # Problem statement, data card, results, figures
├── notebooks/               # Exploratory analysis and evaluation notebooks
├── src/
│   ├── cleaning/            # Crop preparation, audit, and split utilities
│   ├── data/                # Dataset and transforms
│   ├── models/              # Baseline CNN and MobileNet builders
│   ├── plots/               # MLflow result visualizations
│   ├── evaluate.py          # Metrics, checkpoint loading, evaluation
│   ├── experiment_tracking.py
│   ├── finetune.py          # MobileNetV3-Small training
│   ├── finetune_mobilenet_v3_large.py
│   └── train.py             # Baseline training
├── tests/                   # Dataset, evaluation, checkpoint, and parity tests
└── README.md
```

## Results Summary

| Model | Selected validation macro F1 | Test macro F1 |
|---|---:|---:|
| Base Cocoa CNN | 0.7806 | 0.7391 |
| MobileNetV3-Small | 0.8867 | 0.8639 |
| MobileNetV3-Large | 0.9258 | 0.8641 |

MobileNetV3-Small is the reported primary model: its test macro F1 is within
0.0002 of Large, with a higher reported pod-borer F1 and a smaller
validation-to-test gap. These results come from the current split and are not
evidence of leakage-free generalization. See
[Experiment Results](docs/results.md) for the analysis and figures.

## Limitations and Risks

### Dataset Limitations

The test set is class-imbalanced, especially for pod borer. Labels include
heuristic resolution rules, and the crop-level validation/test split may place
crops from the same source image in both sets. Near-duplicate crops are not
removed by the exact-duplicate filter. These issues can affect measured
generalization; see the [Data Card](docs/datacard.md) and
[Experiment Results](docs/results.md).

### Expected Use and Non-Use

This model is an experimental classification aid. It has not been established
as a validated diagnostic system for field decisions.

## Roadmap

Potential next steps:

- Implement source-image-grouped validation/test splits and reevaluate models.
- Add a documented, end-to-end data preparation command.
- Complete class counts and dataset citations in the data card.
- Add reproducible seed configuration and inference examples.
- Review performance on an independently collected dataset.

## Contributing

Contributions should include a concise description of the change and relevant
tests. For model or data changes, document the evaluation procedure and avoid
using the held-out test set for tuning.

## License



## Acknowledgments and References

