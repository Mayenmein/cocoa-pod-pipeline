import torch

from src.evaluate import load_model_from_checkpoint
from src.models.baseline import BaseCocoaCNN
from src.models.mobilenet import build_mobilenet_v3_large, build_mobilenet_v3_small


def test_load_legacy_base_checkpoint_without_architecture_metadata(tmp_path) -> None:
    class_to_idx = {"healthy": 0, "pod borer": 1, "black pod rot": 2}
    model = BaseCocoaCNN(num_classes=len(class_to_idx))
    checkpoint_path = tmp_path / "legacy_base.pt"
    torch.save(
        {
            "class_to_idx": class_to_idx,
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    loaded_model, _ = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        class_to_idx=class_to_idx,
    )

    assert isinstance(loaded_model, BaseCocoaCNN)
    assert not loaded_model.training


def test_load_model_from_mobilenet_checkpoint(tmp_path) -> None:
    class_to_idx = {"healthy": 0, "pod borer": 1, "black pod rot": 2}
    model = build_mobilenet_v3_small(num_classes=len(class_to_idx), pretrained=False)
    checkpoint_path = tmp_path / "mobilenet.pt"
    torch.save(
        {
            "arch": "mobilenet_v3_small",
            "class_to_idx": class_to_idx,
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    loaded_model, checkpoint = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        class_to_idx=class_to_idx,
    )

    assert checkpoint["arch"] == "mobilenet_v3_small"
    assert isinstance(loaded_model, type(model))
    assert not loaded_model.training


def test_load_model_from_mobilenet_v3_large_checkpoint(tmp_path) -> None:
    class_to_idx = {"healthy": 0, "pod borer": 1, "black pod rot": 2}
    model = build_mobilenet_v3_large(num_classes=len(class_to_idx), pretrained=False)
    checkpoint_path = tmp_path / "mobilenet_v3_large.pt"
    torch.save(
        {
            "arch": "mobilenet_v3_large",
            "class_to_idx": class_to_idx,
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path,
    )

    loaded_model, checkpoint = load_model_from_checkpoint(
        checkpoint_path=checkpoint_path,
        class_to_idx=class_to_idx,
    )

    assert checkpoint["arch"] == "mobilenet_v3_large"
    assert isinstance(loaded_model, type(model))
    assert not loaded_model.training
