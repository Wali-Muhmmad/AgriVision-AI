"""AgriVision AI Streamlit application entry point."""

import streamlit as st

from src.config import DEVICE, YAML_PATH, YOLO_PATH, load_class_names
from src.models import load_yolo
from src.pages import (
    render_about_project,
    render_batch_detection,
    render_csv_reports,
    render_evaluation_reports,
    render_faster_detection,
    render_fruit_counting,
    render_home_dashboard,
    render_model_comparison,
    render_prediction_history,
    render_ripeness_analysis,
    render_yield_estimation,
    render_yolo_detection,
)
from src.theme import apply_dark_theme

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="wide",
)

apply_dark_theme()

try:
    CLASS_NAMES = load_class_names(str(YAML_PATH))
except Exception as exc:
    st.error(f"Could not read data.yaml at '{YAML_PATH}': {exc}")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []
if "results" not in st.session_state:
    st.session_state.results = {}
if "reports" not in st.session_state:
    st.session_state.reports = []

st.title("🌱 AgriVision AI")
st.markdown("### Smart Fruit Detection & Ripeness Analysis")
st.caption("Computer Vision Based Fruit Analysis System")

st.sidebar.title("🌿 AgriVision AI")
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home Dashboard",
        "YOLOv8 Detection",
        "Faster R-CNN Detection",
        "Model Comparison",
        "Fruit Counting",
        "Ripeness Analysis",
        "Yield Estimation",
        "Batch Detection",
        "CSV Reports",
        "Prediction History",
        "Evaluation & Reports",
        "About Project",
    ],
)

confidence = st.sidebar.slider("Detection Confidence", 0.10, 0.95, 0.25, 0.05)

st.sidebar.divider()
st.sidebar.success("AI System Ready")
st.sidebar.write("Device:", str(DEVICE).upper())
st.sidebar.write("Fruit Classes:", len(CLASS_NAMES))

if not YOLO_PATH.exists():
    st.error(f"YOLOv8 model file not found at '{YOLO_PATH}'.")
    st.stop()

try:
    yolo_model = load_yolo()
except Exception as exc:
    st.error(f"YOLO loading error: {exc}")
    st.stop()

if page == "Home Dashboard":
    render_home_dashboard(CLASS_NAMES)
elif page == "YOLOv8 Detection":
    render_yolo_detection(yolo_model, CLASS_NAMES, confidence)
elif page == "Faster R-CNN Detection":
    render_faster_detection(CLASS_NAMES, confidence)
elif page == "Model Comparison":
    render_model_comparison(yolo_model, CLASS_NAMES, confidence)
elif page == "Fruit Counting":
    render_fruit_counting()
elif page == "Ripeness Analysis":
    render_ripeness_analysis()
elif page == "Yield Estimation":
    render_yield_estimation()
elif page == "Batch Detection":
    render_batch_detection(yolo_model, CLASS_NAMES, confidence)
elif page == "CSV Reports":
    render_csv_reports()
elif page == "Prediction History":
    render_prediction_history()
elif page == "Evaluation & Reports":
    render_evaluation_reports()
elif page == "About Project":
    render_about_project(CLASS_NAMES)

st.divider()
st.caption("AgriVision AI | Computer Vision Semester Project")
