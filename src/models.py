"""Model loading and object detection inference for YOLOv8 and Faster R-CNN."""

import time
from typing import Any

import streamlit as st
import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

from src.config import DEVICE, FASTER_PATH, YOLO_PATH


@st.cache_resource
def load_yolo() -> YOLO:
    """Load and cache the trained YOLOv8 model."""
    return YOLO(str(YOLO_PATH))


@st.cache_resource
def load_faster(num_classes: int) -> torch.nn.Module:
    """Load and cache the Faster R-CNN ResNet50-FPN model."""
    if not FASTER_PATH.exists():
        raise FileNotFoundError(
            f"Faster R-CNN weights not found at '{FASTER_PATH}'. "
            "Place FasterRCNN_Custom.pth inside the models/ directory."
        )

    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes + 1,
    )

    checkpoint = torch.load(
        str(FASTER_PATH),
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            state = checkpoint["model"]
        else:
            state = checkpoint
    else:
        state = checkpoint.state_dict()

    if isinstance(state, dict):
        state = {
            k.replace("module.", "", 1): v
            for k, v in state.items()
        }

    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


def run_yolo(
    image: Image.Image,
    yolo_model: YOLO,
    class_names: dict[int, str],
    confidence: float,
) -> tuple[Image.Image, list[dict[str, Any]], float]:
    """Run YOLOv8 inference on an image and return annotated image, detections, and elapsed seconds."""
    start = time.time()
    result = yolo_model.predict(
        source=image,
        conf=confidence,
        verbose=False,
        device=str(DEVICE),
    )[0]
    elapsed = time.time() - start

    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        score = float(box.conf[0])
        name = class_names.get(class_id, str(class_id))
        detections.append({
            "Fruit": name,
            "Confidence": round(score * 100, 2),
        })

    return annotated, detections, elapsed


def run_faster(
    image: Image.Image,
    class_names: dict[int, str],
    confidence: float,
) -> tuple[Image.Image, list[dict[str, Any]], float]:
    """Run Faster R-CNN inference on an image and return annotated image, detections, and elapsed seconds."""
    faster_model = load_faster(len(class_names))
    tensor = to_tensor(image).to(DEVICE)

    start = time.time()
    with torch.inference_mode():
        output = faster_model([tensor])[0]
    elapsed = time.time() - start

    boxes = output["boxes"].cpu()
    labels = output["labels"].cpu()
    scores = output["scores"].cpu()

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    detections = []

    for box, label, score in zip(boxes, labels, scores):
        score_val = float(score)
        if score_val < confidence:
            continue

        class_id = int(label) - 1
        name = class_names.get(class_id, f"Class {class_id}")
        x1, y1, x2, y2 = [float(v) for v in box]

        draw.rectangle([x1, y1, x2, y2], outline="#00FF66", width=3)
        draw.text((x1, max(0.0, y1 - 15)), f"{name} {score_val:.2f}", fill="#00FF66")

        detections.append({
            "Fruit": name,
            "Confidence": round(score_val * 100, 2),
        })

    return annotated, detections, elapsed
