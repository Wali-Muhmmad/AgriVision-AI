"""Streamlit custom dark theme styling for AgriVision AI."""

import streamlit as st

DARK_THEME_CSS = """
<style>

/* MAIN BACKGROUND */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: #0B141B !important;
    color: #F1F5F9 !important;
}

/* TOP HEADER */
header[data-testid="stHeader"] {
    background-color: #0B141B !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #14232D !important;
}

[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}

/* HEADINGS */
h1, h2, h3, h4 {
    color: #4ADE80 !important;
}

/* NORMAL TEXT */
p, label, li,
[data-testid="stMarkdownContainer"] {
    color: #E2E8F0;
}

/* FEATURE CARDS AND SUCCESS MESSAGES */
[data-testid="stAlert"],
[data-testid="stAlert"] > div {
    background-color: #1B302B !important;
    color: #F1F5F9 !important;
    border: 1px solid #28734B !important;
    border-radius: 12px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div {
    color: #F1F5F9 !important;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background-color: #1D2B36 !important;
    border: 1px solid #28634A !important;
    padding: 18px !important;
    border-radius: 12px !important;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #4ADE80 !important;
}

/* BUTTONS */
.stButton > button,
.stDownloadButton > button {
    background-color: #166534 !important;
    color: #FFFFFF !important;
    border: 1px solid #22C55E !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #15803D !important;
    color: #FFFFFF !important;
    border: 1px solid #4ADE80 !important;
}

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background-color: #1D2B36 !important;
    border: 1px solid #28634A !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

[data-testid="stFileUploader"] * {
    color: #F1F5F9 !important;
}

/* INPUTS AND SELECT BOXES */
.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div,
.stTextArea textarea {
    background-color: #1D2B36 !important;
    color: #FFFFFF !important;
    border-color: #3B6653 !important;
}

/* RADIO AND CHECKBOX */
.stRadio label,
.stCheckbox label {
    color: #F1F5F9 !important;
}

/* DATA TABLE */
[data-testid="stDataFrame"] {
    border: 1px solid #285C48 !important;
    border-radius: 10px !important;
}

/* DIVIDERS */
hr {
    border-color: #315344 !important;
}

/* CAPTIONS */
.stCaption {
    color: #94A3B8 !important;
}

</style>
"""


def apply_dark_theme() -> None:
    """Inject the custom dark theme stylesheet into the Streamlit app."""
    st.markdown(DARK_THEME_CSS, unsafe_allow_html=True)
