"""Analytics, ripeness classification, yield estimation, and session history helpers."""

from typing import Any

import pandas as pd
import streamlit as st

from src.config import FRUIT_WEIGHTS_KG


def summarize_detections(detections: list[dict[str, Any]]) -> tuple[int, float]:
    """Return total detection count and mean confidence percentage."""
    count = len(detections)
    average = sum(x["Confidence"] for x in detections) / count if count else 0.0
    return count, average


def analyze_ripeness(detections: list[dict[str, Any]]) -> dict[str, int]:
    """Count detected fruits across ripeness categories."""
    ripeness = {
        "Ripe": 0,
        "Unripe": 0,
        "Overripe": 0,
        "Rotten": 0,
        "Other": 0,
    }

    for item in detections:
        name = item["Fruit"].lower()
        if "overripe" in name:
            ripeness["Overripe"] += 1
        elif "unripe" in name:
            ripeness["Unripe"] += 1
        elif "rotten" in name:
            ripeness["Rotten"] += 1
        elif "ripe" in name:
            ripeness["Ripe"] += 1
        else:
            ripeness["Other"] += 1

    return ripeness


def estimate_yield_kg(detections: list[dict[str, Any]]) -> float:
    """Estimate approximate yield in kilograms from detected fruit classes."""
    total_kg = 0.0
    for item in detections:
        fruit = item["Fruit"].split()[0]
        total_kg += FRUIT_WEIGHTS_KG.get(fruit, 0.15)
    return total_kg


def save_history(
    filename: str,
    model_name: str,
    detections: list[dict[str, Any]],
    elapsed: float,
) -> None:
    """Append detection summary and detailed report into Streamlit session state."""
    count, avg = summarize_detections(detections)

    st.session_state.history.append({
        "Image": filename,
        "Model": model_name,
        "Detected Fruits": count,
        "Average Confidence": round(avg, 2),
        "Inference Time": round(elapsed, 3),
    })

    st.session_state.reports.append({
        "Image": filename,
        "Model": model_name,
        "Detections": detections,
        "Inference Time": round(elapsed, 3),
    })


def show_metrics(detections: list[dict[str, Any]], elapsed: float) -> pd.DataFrame:
    """Render metric cards and a detection table in Streamlit."""
    count, average = summarize_detections(detections)

    a, b, c = st.columns(3)
    a.metric("Detected Fruits", count)
    b.metric("Average Confidence", f"{average:.2f}%")
    c.metric("Inference Time", f"{elapsed:.3f}s")

    if detections:
        df = pd.DataFrame(detections)
        st.dataframe(df, use_container_width=True, hide_index=True)
        return df

    st.warning("No fruits detected in this image.")
    return pd.DataFrame(columns=["Fruit", "Confidence"])
