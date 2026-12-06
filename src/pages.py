"""Page renderers for the AgriVision AI Streamlit dashboard."""

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from src.analytics import (
    analyze_ripeness,
    estimate_yield_kg,
    save_history,
    show_metrics,
    summarize_detections,
)
from src.models import run_faster, run_yolo


def upload_image(key: str):
    """Render an image file uploader and return (uploaded_file, RGB PIL Image)."""
    file = st.file_uploader(
        "Upload Fruit Image",
        type=["jpg", "jpeg", "png"],
        key=key,
    )
    if file is not None:
        return file, Image.open(file).convert("RGB")
    return None, None


def render_home_dashboard(class_names: dict[int, str]) -> None:
    """Render the Home Dashboard overview page."""
    st.header("📊 Home Dashboard")

    total = len(st.session_state.history)
    yolo_count = sum(1 for x in st.session_state.history if x["Model"] == "YOLOv8")
    faster_count = sum(1 for x in st.session_state.history if x["Model"] == "Faster R-CNN")

    a, b, c, d = st.columns(4)
    a.metric("Total Analyses", total)
    b.metric("YOLOv8 Analyses", yolo_count)
    c.metric("Faster R-CNN Analyses", faster_count)
    d.metric("Fruit Classes", len(class_names))

    st.divider()
    st.subheader("Project Features")

    features = [
        "YOLOv8 Fruit Detection",
        "Faster R-CNN Detection",
        "Model Comparison",
        "Fruit Counting",
        "Ripeness Analysis",
        "Yield Estimation",
        "Batch Detection",
        "CSV Reports",
        "Prediction History",
        "Evaluation Reports",
    ]
    cols = st.columns(2)
    for i, feature in enumerate(features):
        cols[i % 2].success("✓ " + feature)

    st.info("Upload a fruit image from the sidebar pages to start analysis.")


def _render_single_detection_page(
    header: str,
    upload_key: str,
    button_label: str,
    spinner_text: str,
    model_key: str,
    csv_label: str,
    csv_filename: str,
    detector_fn,
    failure_prefix: str,
) -> None:
    """Shared layout for single-image YOLOv8 and Faster R-CNN detection pages."""
    st.header(header)
    file, image = upload_image(upload_key)

    if image is None:
        return

    st.image(image, caption="Original Image", width=500)

    if st.button(button_label, type="primary"):
        with st.spinner(spinner_text):
            try:
                annotated, detections, elapsed = detector_fn(image)
                st.session_state.results[model_key] = {
                    "image": annotated,
                    "detections": detections,
                    "time": elapsed,
                    "filename": file.name,
                }
                save_history(file.name, model_key, detections, elapsed)
            except Exception as exc:
                st.error(f"{failure_prefix}{exc}")

    result = st.session_state.results.get(model_key)
    if result:
        st.subheader("Detection Output")
        st.image(result["image"], width=650)
        df = show_metrics(result["detections"], result["time"])
        if not df.empty:
            st.download_button(
                csv_label,
                df.to_csv(index=False),
                csv_filename,
                "text/csv",
            )


def render_yolo_detection(
    yolo_model: YOLO,
    class_names: dict[int, str],
    confidence: float,
) -> None:
    """Render the YOLOv8 Fruit Detection page."""
    _render_single_detection_page(
        header="🍎 YOLOv8 Fruit Detection",
        upload_key="yolo_upload",
        button_label="Run YOLOv8 Detection",
        spinner_text="YOLOv8 analyzing image...",
        model_key="YOLOv8",
        csv_label="Download YOLO CSV",
        csv_filename="yolo_results.csv",
        detector_fn=lambda img: run_yolo(img, yolo_model, class_names, confidence),
        failure_prefix="YOLO detection error: ",
    )


def render_faster_detection(
    class_names: dict[int, str],
    confidence: float,
) -> None:
    """Render the Faster R-CNN Fruit Detection page."""
    _render_single_detection_page(
        header="🔍 Faster R-CNN Fruit Detection",
        upload_key="faster_upload",
        button_label="Run Faster R-CNN Detection",
        spinner_text="Loading Faster R-CNN and analyzing...",
        model_key="Faster R-CNN",
        csv_label="Download Faster R-CNN CSV",
        csv_filename="faster_rcnn_results.csv",
        detector_fn=lambda img: run_faster(img, class_names, confidence),
        failure_prefix=(
            "Faster R-CNN loading/inference failed. "
            "Ensure FasterRCNN_Custom.pth is present and matches the model architecture.\n\n"
        ),
    )


def render_model_comparison(
    yolo_model: YOLO,
    class_names: dict[int, str],
    confidence: float,
) -> None:
    """Render side-by-side comparison between YOLOv8 and Faster R-CNN."""
    st.header("⚖️ YOLOv8 vs Faster R-CNN")
    file, image = upload_image("compare_upload")

    if image is None:
        return

    st.image(image, caption="Input Image", width=500)

    if st.button("Compare Both Models", type="primary"):
        comparison = {}
        try:
            with st.spinner("Running YOLOv8..."):
                y_img, y_det, y_time = run_yolo(image, yolo_model, class_names, confidence)
            comparison["YOLOv8"] = {"image": y_img, "detections": y_det, "time": y_time}

            with st.spinner("Running Faster R-CNN..."):
                f_img, f_det, f_time = run_faster(image, class_names, confidence)
            comparison["Faster R-CNN"] = {"image": f_img, "detections": f_det, "time": f_time}

            st.session_state.results["Comparison"] = comparison
            save_history(file.name, "YOLOv8", y_det, y_time)
            save_history(file.name, "Faster R-CNN", f_det, f_time)
        except Exception as exc:
            st.error(f"Comparison error: {exc}")

    comparison = st.session_state.results.get("Comparison")
    if not comparison:
        return

    y = comparison["YOLOv8"]
    f = comparison["Faster R-CNN"]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("YOLOv8")
        st.image(y["image"], use_container_width=True)
    with col2:
        st.subheader("Faster R-CNN")
        st.image(f["image"], use_container_width=True)

    y_count, y_avg = summarize_detections(y["detections"])
    f_count, f_avg = summarize_detections(f["detections"])

    comparison_df = pd.DataFrame([
        {
            "Model": "YOLOv8",
            "Detection Count": y_count,
            "Average Confidence": y_avg,
            "Inference Time": y["time"],
        },
        {
            "Model": "Faster R-CNN",
            "Detection Count": f_count,
            "Average Confidence": f_avg,
            "Inference Time": f["time"],
        },
    ])

    st.subheader("Comparison Results")
    st.dataframe(comparison_df, use_container_width=True)

    charts = [
        ("Graph 1: Detection Count", "Detection Count", "Detection Count Comparison"),
        ("Graph 2: Average Confidence", "Average Confidence", "Average Confidence Comparison"),
        ("Graph 3: Inference Time", "Inference Time", "Inference Time Comparison"),
    ]
    for subheader, metric_col, title in charts:
        st.subheader(subheader)
        st.plotly_chart(
            px.bar(comparison_df, x="Model", y=metric_col, color="Model", title=title),
            use_container_width=True,
        )

    st.subheader("Graph 4: Fruit-wise Comparison")
    fruit_counts = []
    for model_name, model_result in comparison.items():
        counts: dict[str, int] = {}
        for item in model_result["detections"]:
            fruit_name = item["Fruit"]
            counts[fruit_name] = counts.get(fruit_name, 0) + 1
        for fruit, count in counts.items():
            fruit_counts.append({"Model": model_name, "Fruit": fruit, "Count": count})

    if fruit_counts:
        fruit_df = pd.DataFrame(fruit_counts)
        st.plotly_chart(
            px.bar(
                fruit_df,
                x="Fruit",
                y="Count",
                color="Model",
                barmode="group",
                title="Fruit-wise Detection Comparison",
            ),
            use_container_width=True,
        )
    else:
        st.info("No fruits detected by either model.")


def _select_model_detections() -> list[dict] | None:
    """Allow selecting detections from prior YOLOv8 or Faster R-CNN runs."""
    options = [k for k in ["YOLOv8", "Faster R-CNN"] if k in st.session_state.results]
    if not options:
        return None
    selected = st.selectbox("Select Model", options)
    return st.session_state.results[selected]["detections"]


def render_fruit_counting() -> None:
    """Render Fruit Counting analytics page."""
    st.header("🍇 Fruit Counting")
    detections = _select_model_detections()

    if detections is None:
        st.info("Run a detection model first.")
        return

    if not detections:
        st.warning("No fruits available to count.")
        return

    df = pd.DataFrame(detections)
    counts = df["Fruit"].value_counts().reset_index()
    counts.columns = ["Fruit", "Count"]

    a, b = st.columns(2)
    a.metric("Total Fruits", len(detections))
    b.metric("Unique Fruit Classes", len(counts))

    st.plotly_chart(
        px.pie(counts, names="Fruit", values="Count", title="Fruit Count Distribution"),
        use_container_width=True,
    )
    st.dataframe(counts, use_container_width=True)


def render_ripeness_analysis() -> None:
    """Render Fruit Ripeness Analysis page."""
    st.header("🍃 Fruit Ripeness Analysis")
    detections = _select_model_detections()

    if detections is None:
        st.info("Run a detection first to analyze ripeness.")
        return

    ripeness = analyze_ripeness(detections)
    ripeness_df = pd.DataFrame(list(ripeness.items()), columns=["Ripeness", "Count"])

    st.plotly_chart(
        px.pie(ripeness_df, names="Ripeness", values="Count", title="Ripeness Distribution"),
        use_container_width=True,
    )
    st.dataframe(ripeness_df, use_container_width=True)


def render_yield_estimation() -> None:
    """Render Approximate Yield Estimation page."""
    st.header("⚖️ Approximate Yield Estimation")
    detections = _select_model_detections()

    if detections is None:
        st.info("Run a detection first.")
        return

    total_kg = estimate_yield_kg(detections)
    st.metric("Estimated Yield", f"{total_kg:.3f} kg")
    st.info(
        "This is an approximate educational estimate based on assumed "
        "average fruit weights. It is not a real weighing system."
    )
    st.metric("Detected Fruit Count", len(detections))


def render_batch_detection(
    yolo_model: YOLO,
    class_names: dict[int, str],
    confidence: float,
) -> None:
    """Render multi-image Batch Detection page."""
    st.header("📦 Batch Fruit Detection")

    files = st.file_uploader(
        "Upload multiple fruit images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    selected_model = st.selectbox("Select Model", ["YOLOv8", "Faster R-CNN"])

    if not (files and st.button("Start Batch Detection", type="primary")):
        return

    batch_data = []
    progress = st.progress(0)

    for i, file in enumerate(files):
        image = Image.open(file).convert("RGB")
        try:
            if selected_model == "YOLOv8":
                annotated, detections, elapsed = run_yolo(image, yolo_model, class_names, confidence)
            else:
                annotated, detections, elapsed = run_faster(image, class_names, confidence)

            count, avg = summarize_detections(detections)
            batch_data.append({
                "Image": file.name,
                "Model": selected_model,
                "Detected Fruits": count,
                "Average Confidence": avg,
                "Inference Time": elapsed,
            })
            save_history(file.name, selected_model, detections, elapsed)

            with st.expander(file.name):
                st.image(annotated, use_container_width=True)
                st.write(detections)
        except Exception as exc:
            st.error(f"{file.name}: {exc}")

        progress.progress((i + 1) / len(files))

    if batch_data:
        batch_df = pd.DataFrame(batch_data)
        st.success("Batch analysis completed!")
        st.dataframe(batch_df, use_container_width=True)
        st.download_button(
            "Download Batch CSV",
            batch_df.to_csv(index=False),
            "batch_report.csv",
            "text/csv",
        )


def render_csv_reports() -> None:
    """Render Downloadable CSV Reports page."""
    st.header("📄 Downloadable CSV Reports")
    if not st.session_state.history:
        st.info("No reports available yet.")
        return

    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)
    st.download_button(
        "Download Complete CSV Report",
        df.to_csv(index=False),
        "agrivision_complete_report.csv",
        "text/csv",
    )


def render_prediction_history() -> None:
    """Render Prediction History page with clear action."""
    st.header("📚 Prediction History")
    if not st.session_state.history:
        st.info("No prediction history available.")
        return

    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True, hide_index=True)

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.session_state.reports = []
        st.session_state.results = {}
        st.rerun()


def render_evaluation_reports() -> None:
    """Render runtime Evaluation & Reports summary charts."""
    st.header("📈 Evaluation & Reports")
    if not st.session_state.history:
        st.info("Analyze images to generate evaluation reports.")
        return

    df = pd.DataFrame(st.session_state.history)

    st.subheader("Model Usage Summary")
    summary_df = (
        df.groupby("Model")
        .agg(
            Total_Analyses=("Image", "count"),
            Total_Detections=("Detected Fruits", "sum"),
            Average_Confidence=("Average Confidence", "mean"),
            Average_Time=("Inference Time", "mean"),
        )
        .reset_index()
    )
    st.dataframe(summary_df, use_container_width=True)

    st.subheader("Detection Count by Model")
    st.plotly_chart(
        px.bar(df, x="Model", y="Detected Fruits", color="Model", title="Detection Count"),
        use_container_width=True,
    )

    st.subheader("Inference Time by Model")
    st.plotly_chart(
        px.box(df, x="Model", y="Inference Time", color="Model", title="Inference Time Distribution"),
        use_container_width=True,
    )

    st.download_button(
        "Download Evaluation Data",
        df.to_csv(index=False),
        "evaluation_report.csv",
        "text/csv",
    )
    st.caption(
        "These are runtime and prediction summaries, not accuracy metrics. "
        "Ground-truth labels are required to calculate precision, recall and mAP."
    )


def render_about_project(class_names: dict[int, str]) -> None:
    """Render About Project documentation page."""
    st.header("🌱 About AgriVision AI")
    st.write(
        """
        AgriVision AI is a Computer Vision based fruit detection system.

        It uses two object detection models:

        1. YOLOv8
        2. Faster R-CNN

        The system detects fruits, counts them, analyzes ripeness,
        compares models and generates downloadable reports.
        """
    )

    st.subheader("Technologies Used")
    st.write(
        """
        - Python
        - Streamlit
        - YOLOv8
        - Faster R-CNN
        - PyTorch
        - OpenCV
        - Pandas
        - Plotly
        """
    )

    st.subheader("Supported Fruits")
    st.write(", ".join(class_names.values()))
    st.success("AgriVision AI - Smart Fruit Detection System")
