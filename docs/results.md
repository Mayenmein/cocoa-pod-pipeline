# Experiment Results & Model Selection

## Model Comparison Overview
Three models were evaluated on the 3-class cocoa pod crop dataset (`black pod rot`, `healthy`, and `pod borer`) across 464 held-out test crops (`193` black pod rot, `239` healthy, `38` pod borer): a from-scratch baseline (`base_cnn`, trained for 11 epochs), `mobilenet_v3_small` (12 epochs), and `mobilenet_v3_large` (12 epochs).

| Model | Selected Val Macro F1 | Held-Out Test Macro F1 | Generalization Gap (Val − Test) | Test Notes |
| :--- | :--- | :--- | :--- | :--- |
| `base_cnn` | 0.7806 | 0.7391 | −0.0415 | Lowest overall macro F1 and weakest `pod borer` F1 |
| `mobilenet_v3_small` | 0.8867 | 0.8639 | −0.0228 | **Selected**: virtually ties Large on test with lighter footprint |
| `mobilenet_v3_large` | 0.9258 | 0.8641 | −0.0617 | Highest validation score, but only +0.0002 test F1 over Small|

![Validation vs. Test Macro F1](images/val_vs_test_macro_f1.png)

## Training Dynamics & Overfitting Analysis
* **`base_cnn`:** Validation macro F1 and validation accuracy fluctuate noticeably across epochs 1–11 (dipping to ~0.64 on epoch 2, peaking around ~0.78 on epoch 7, and ending around ~0.74–0.77 on epoch 11), with `train.loss` dropping to ~0.46 while `val.loss` bottoms out around epoch 7 and rises slightly by epoch 11.
* **`mobilenet_v3_small`:** `train.loss` falls steadily from ~0.55 down below ~0.10 after backbone unfreezing (after epoch 2), while `val.loss` reaches its lowest point around epoch 5 (~0.29) and fluctuates upward into the ~0.30–0.38 range in later epochs—indicating mild-to-moderate late-epoch overfitting while validation macro F1 stays steady around ~0.86–0.89.
* **`mobilenet_v3_large`:** `train.loss` drops sharply to ~0.04 by epochs 9–12, whereas `val.loss` reaches its minimum around epoch 4 (~0.22) and climbs steadily afterward to ~0.31–0.33, even as validation macro F1 climbs to ~0.9258 on epoch 12. This divergence—stronger validation F1 alongside rising validation loss and a `0.0617` drop from selected validation F1 (`0.9258`) to test F1 (`0.8641`)—shows `mobilenet_v3_large` overfits more strongly to the validation/training distribution than `mobilenet_v3_small`.

![Loss and Learning Rate Curves](images/loss_curves.png)
![Validation Trajectories](images/val_trajectories.png)

## Per-Class Test Performance & Error Modes
Across all three models, `pod borer` has the smallest test support (`38` crops vs. `239` `healthy` and `193` `black pod rot`) and is the most challenging class.

* **`base_cnn`:** Achieves strong `pod borer` recall (~0.79, `30/38`) at the cost of low precision (~0.51), producing noticeable false positives from `black pod rot` (`19`) and `healthy` (`10`), alongside `34` `black pod rot` crops predicted as `healthy` and `30` `healthy` crops predicted as `black pod rot`.
* **`mobilenet_v3_small`:** Improves `pod borer` F1 to ~0.83 (`32/38` true positives, precision ~0.82, recall ~0.84), `healthy` F1 to ~0.90 (`218/239` true positives, precision ~0.89, recall ~0.91), and `black pod rot` F1 to ~0.86 (`163/193` true positives, precision ~0.87, recall ~0.84). Main remaining errors are `24` `black pod rot` crops predicted as `healthy` and `20` `healthy` crops predicted as `black pod rot`.
* **`mobilenet_v3_large`:** Achieves slightly higher `healthy` recall (`226/239`, ~0.95) and `black pod rot` precision (~0.90), but has slightly lower `pod borer` F1 (~0.80, `30/38` true positives) and the exact same `black pod rot` vs. `healthy` confusion counts (`24` and `12` respectively).

![Test Per-Class Metrics](images/test_per_class_metrics.png)
![Test Confusion Matrices](images/test_confusion_matrices.png)

## Final Model Decision
**`mobilenet_v3_small` is selected as the primary model.** It achieves a held-out test macro F1 (`0.8639`) within `0.0002` of `mobilenet_v3_large` (`0.8641`), delivers higher `pod borer` F1 (~0.83 vs. ~0.80) and a smaller validation-to-test macro F1 drop (`0.0228` vs. `0.0617`), and requires substantially fewer compute and memory resources for practical deployment and interactive dashboards.