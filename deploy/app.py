from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models, transforms

# Canonical class order — update to match your metadata/class_to_idx.json if different
DEFAULT_CLASSES: list[str] = [
    "black pod rot",
    "healthy",
    "pod borer",
]

DEFAULT_MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "checkpoints/mobilenet_v3_small/ckpt_ep10_f1_0.8867.pt",
)


def _get_preprocess() -> transforms.Compose:
    """224x224 preprocessing matching MobileNetV3 training expectations."""
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def _extract_state_dict(raw_obj: Any) -> dict[str, torch.Tensor]:
    if isinstance(raw_obj, dict):
        for key in ("model_state_dict", "state_dict", "model", "net"):
            if key in raw_obj and isinstance(raw_obj[key], dict):
                return raw_obj[key]
    if isinstance(raw_obj, dict) and all(isinstance(v, torch.Tensor) for v in raw_obj.values()):
        return raw_obj
    raise ValueError("Unsupported checkpoint format: expected a state_dict or checkpoint dict.")


def _clean_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        new_k = k
        for prefix in ("module.", "model."):
            if new_k.startswith(prefix):
                new_k = new_k[len(prefix) :]
        cleaned[new_k] = v
    return cleaned


@st.cache_resource(show_spinner="Loading MobileNetV3-Small checkpoint...")
def load_classifier(checkpoint_path: str, num_classes: int = 3) -> tuple[torch.nn.Module, list[str], torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. "
            "Set MODEL_PATH or place your MobileNetV3-Small .pt file at models/best_model.pt."
        )

    checkpoint = torch.load(path, map_location=device)
    classes = DEFAULT_CLASSES
    if isinstance(checkpoint, dict):
        if "classes" in checkpoint and isinstance(checkpoint["classes"], (list, tuple)):
            classes = [str(c) for c in checkpoint["classes"]]
        elif "class_to_idx" in checkpoint and isinstance(checkpoint["class_to_idx"], dict):
            idx_to_class = {int(v): str(k) for k, v in checkpoint["class_to_idx"].items()}
            classes = [idx_to_class[i] for i in sorted(idx_to_class)]

    # Try importing a custom builder from src.models first if present, else torchvision MobileNetV3-Small
    model: torch.nn.Module | None = None
    try:
        from src.models import build_model  # type: ignore[attr-defined]

        model = build_model(arch="mobilenet_v3_small", num_classes=len(classes), pretrained=False)
    except Exception:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_features, len(classes))
        _ = weights

    raw_sd = _extract_state_dict(checkpoint)
    cleaned_sd = _clean_state_dict_keys(raw_sd)
    model.load_state_dict(cleaned_sd, strict=False)
    model.to(device)
    model.eval()
    return model, classes, device


def predict_image(
    image: Image.Image,
    model: torch.nn.Module,
    classes: list[str],
    device: torch.device,
) -> tuple[str, float, dict[str, float]]:
    # Respect EXIF orientation from phone/camera photos
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    tensor = _get_preprocess()(oriented).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    prob_map = {cls_name: float(probs[i]) for i, cls_name in enumerate(classes)}
    best_idx = int(probs.argmax())
    pred_label = classes[best_idx]
    confidence = float(probs[best_idx])
    return pred_label, confidence, prob_map


def render_guidance(label: str) -> None:
    normalized = label.lower().strip()
    if "healthy" in normalized:
        st.success("**Healthy pod:** No visible signs of black pod rot lesion or pod borer damage detected.")
    elif "black pod" in normalized or "rot" in normalized:
        st.warning(
            "**Black Pod Rot indicator:** Dark lesions/rot detected. Promptly isolate or remove affected pods "
            "and follow local extension guidance to limit spread."
        )
    elif "borer" in normalized:
        st.warning(
            "**Pod Borer indicator:** Pest-related pod symptoms detected. Inspect pod husks closely and "
            "consult agricultural extension recommendations for pest management."
        )
    else:
        st.info(f"Predicted class: **{label}**")


def main() -> None:
    st.set_page_config(
        page_title="Cocoa Pod Classifier (MobileNetV3-Small)",
        page_icon="🍫",
        layout="centered",
    )

    st.title("Cocoa Pod Disease & Pest Classifier")
    st.caption(
        "Powered by **MobileNetV3-Small** (Test Macro F1: `0.8639`) for classifying "
        "cocoa pod conditions across **Healthy**, **Black Pod Rot**, and **Pod Borer**."
    )

    st.info(
        "**Photo tip:** This model was trained on cropped single-pod bounding boxes. "
        "For best results, upload a clear, close-up photo of **one cocoa pod** rather than a wide canopy shot."
    )

    checkpoint_path = st.sidebar.text_input("Checkpoint Path", value=DEFAULT_MODEL_PATH)
    uploaded_file = st.file_uploader(
        "Upload a cocoa pod image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.markdown("Upload a `.jpg`, `.jpeg`, `.png`, or `.webp` image above to run inference.")
        return

    try:
        model, classes, device = load_classifier(checkpoint_path)
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        return

    uploaded_file.seek(0)
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")

    with st.spinner("Running inference..."):
        pred_label, confidence, prob_map = predict_image(image, model, classes, device)

    img_col, res_col = st.columns([1, 2], gap="large")

    with img_col:
        st.subheader("Reference")
        st.image(image, caption="Uploaded Pod Image", width=220)

    with res_col:
        st.subheader("Prediction")
        col1, col2 = st.columns(2)
        col1.metric("Predicted Class", pred_label)
        col2.metric("Confidence", f"{confidence * 100:.1f}%")

        render_guidance(pred_label)

    st.divider()
    st.subheader("Class Probabilities")
    st.bar_chart(prob_map)
    
if __name__ == "__main__":
    main()