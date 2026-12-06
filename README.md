# 🌱 AgriVision AI — Smart Fruit Detection & Ripeness Analysis

**AgriVision AI** is a computer vision application built with **Streamlit**, **YOLOv8**, and **Faster R-CNN (ResNet50-FPN)** for automated fruit detection, ripeness classification, fruit counting, approximate yield estimation, and model performance comparison across **32 fruit-ripeness classes**.

---

## ✨ Key Features

- **Dual Object Detection Models:** Run inference with **YOLOv8n** (`best.pt`) and **Faster R-CNN** (`FasterRCNN_Custom.pth`).
- **32 Fruit & Ripeness Classes:** Detects **8 fruit types** (*Apple, Banana, Grape, Mango, Melon, Orange, Peach, Pear*) across **4 ripeness stages** (*Unripe, Ripe, Overripe, Rotten*).
- **Side-by-Side Model Comparison:** Compares detection counts, average confidence, inference speed, and per-class detections using interactive Plotly charts.
- **Analytics & Yield Estimation:** Class distribution pie charts, ripeness stage breakdown, and approximate weight-based yield estimation.
- **Batch Processing & Reporting:** Multi-image batch detection, session prediction history, and downloadable CSV reports.

---

## 📁 Project Structure

```text
AgriVision-AI/
├── app.py                        # Streamlit entry point
├── configs/
│   └── data.yaml                 # Dataset class definitions & relative paths
├── src/
│   ├── __init__.py
│   ├── config.py                 # Path resolution, device setup & fruit weights
│   ├── theme.py                  # Custom dark theme stylesheet
│   ├── models.py                 # YOLOv8 & Faster R-CNN loaders + inference
│   ├── analytics.py              # Ripeness analysis, yield & history helpers
│   └── pages.py                  # Dashboard page renderers
├── models/
│   ├── YOLOv8n/                  # Base YOLOv8n training configuration
│   └── YOLOv8n_Final/            # Trained YOLOv8n weights (best.pt, last.pt) & plots
│       ├── weights/
│       ├── args.yaml
│       ├── results.csv
│       └── *.png / *.jpg
├── dataset/
│   ├── data.yaml
│   ├── README.dataset.txt
│   └── README.roboflow.txt       # (train/, valid/, test/ stored locally, gitignored)
├── assets/                       # Training curves & evaluation visuals
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📊 Dataset & Training Summary

- **Dataset Source:** [Fruitectives v2 (Roboflow Universe)](https://universe.roboflow.com/fruitectives-team/fruitectives/dataset/2) (License: CC BY 4.0)
- **Local Split Counts:** 8,128 training images, 1,232 validation images, 612 test images (9,972 total images)
- **YOLOv8n Training (`models/YOLOv8n_Final`):**
  - Image size: `416 × 416`, Batch size: `16`, Epochs: `5`
  - Final Epoch Metrics (`results.csv`):
    - **Precision (B):** `0.6386`
    - **Recall (B):** `0.6482`
    - **mAP@50 (B):** `0.6937`
    - **mAP@50-95 (B):** `0.5402`

<p align="center">
  <img src="assets/yolov8_results.png" alt="YOLOv8 Training Results" width="85%" />
</p>

<p align="center">
  <img src="assets/confusion_matrix_normalized.png" alt="Normalized Confusion Matrix" width="48%" />
  <img src="assets/box_pr_curve.png" alt="Box Precision-Recall Curve" width="48%" />
</p>

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/Wali-Muhmmad/AgriVision-AI.git
cd AgriVision-AI
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Streamlit App
```bash
streamlit run app.py
```

> **Note on Large Files:**
> - **YOLOv8n weights** (`models/YOLOv8n_Final/weights/best.pt`) are included directly in this repository so YOLOv8 detection works out of the box.
> - **Faster R-CNN checkpoints** (`FasterRCNN_Custom.pth`, ~166 MB) and the full image **dataset** (`train/`, `valid/`, `test/`) exceed GitHub's 100 MB file limit and are excluded via `.gitignore`. To enable Faster R-CNN pages locally, place `FasterRCNN_Custom.pth` inside `models/`.
> - You can override the base directory if needed via the `AGRIVISION_BASE_DIR` environment variable.

---

## 🛠️ Tech Stack

- **Frameworks:** PyTorch, Torchvision, Ultralytics YOLOv8, Streamlit
- **Data & Visualization:** Pandas, Plotly, PyYAML, Pillow, OpenCV
