"""Configuration, path resolution, and dataset class metadata for AgriVision AI."""

import os
from pathlib import Path

import streamlit as st
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = Path(os.environ.get("AGRIVISION_BASE_DIR", PROJECT_ROOT))

MODELS_DIR = BASE_DIR / "models"
YOLO_PATH = MODELS_DIR / "YOLOv8n_Final" / "weights" / "best.pt"
FASTER_PATH = MODELS_DIR / "FasterRCNN_Custom.pth"


def resolve_yaml_path() -> Path:
    """Resolve the dataset YAML path from configs/, dataset/, or project root."""
    candidates = [
        BASE_DIR / "configs" / "data.yaml",
        BASE_DIR / "dataset" / "data.yaml",
        BASE_DIR / "data.yaml",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


YAML_PATH = resolve_yaml_path()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Approximate average fruit weights (kg) used for educational yield estimation.
FRUIT_WEIGHTS_KG = {
    "Apple": 0.18,
    "Banana": 0.12,
    "Grape": 0.005,
    "Mango": 0.30,
    "Melon": 1.00,
    "Orange": 0.15,
    "Peach": 0.15,
    "Pear": 0.18,
}


@st.cache_data
def load_class_names(yaml_path: str) -> dict[int, str]:
    """Load class ID-to-name mapping from data.yaml."""
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data.get("names", [])
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}
