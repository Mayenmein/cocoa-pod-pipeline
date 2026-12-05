import pytest

from src.evaluate import compute_detailed_metrics


def test_detailed_metrics_cover_averages_classes_and_confusion_matrix() -> None:
    report = compute_detailed_metrics(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        class_to_idx={"healthy": 0, "black pod rot": 1, "pod borer": 2},
    )

    assert report["accuracy"] == pytest.approx(0.75)
    assert report["acc"] == pytest.approx(0.75)
    assert report["macro"]["f1"] == pytest.approx((2 / 3 + 0.8) / 3)
    assert report["macro_f1"] == report["macro"]["f1"]
    assert report["per_class"]["healthy"]["recall"] == pytest.approx(0.5)
    assert report["per_class"]["pod borer"]["precision"] == 0.0
    assert report["per_class"]["pod borer"]["support"] == 0
    assert report["confusion_matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [0, 0, 0],
    ]


def test_detailed_metrics_reject_mismatched_target_lengths() -> None:
    with pytest.raises(ValueError, match="same number of samples"):
        compute_detailed_metrics(
            y_true=[0],
            y_pred=[],
            class_to_idx={"healthy": 0},
        )


def test_detailed_metrics_support_empty_inputs() -> None:
    report = compute_detailed_metrics(
        y_true=[],
        y_pred=[],
        class_to_idx={"healthy": 0, "pod borer": 1},
    )

    assert report["accuracy"] == 0.0
    assert report["macro"]["f1"] == 0.0
    assert report["confusion_matrix"] == [[0, 0], [0, 0]]
