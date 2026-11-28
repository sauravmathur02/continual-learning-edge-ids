"""Reusable UI Components and Plotly Chart Builders for CL-IDS Dashboard."""

import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

REPORTS_DIR = Path("experiments/reports")
CM_DIR = REPORTS_DIR / "corrected_confusion_matrices"
SCALERS_DIR = Path("models/scalers")

CLASSES = ["BENIGN", "DoS Hulk", "PortScan", "DDoS", "FTP-Patator", "SSH-Patator"]
CLASS_COLORS = {
    "BENIGN": "#3fb950",
    "DoS Hulk": "#f85149",
    "PortScan": "#d29922",
    "DDoS": "#f0883e",
    "FTP-Patator": "#a371f7",
    "SSH-Patator": "#58a6ff",
}

# --- Cached Data Loading Functions ---

@st.cache_data
def load_phase3_results() -> Dict[str, Any]:
    p = REPORTS_DIR / "corrected_phase3_results.json"
    if not p.exists():
        st.error(f"Missing results file: {p}")
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_model_comparison_df() -> pd.DataFrame:
    p = REPORTS_DIR / "corrected_model_comparison.csv"
    if not p.exists():
        st.error(f"Missing comparison file: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)

@st.cache_data
def load_class_distribution_df() -> pd.DataFrame:
    p = REPORTS_DIR / "corrected_class_distribution.csv"
    if not p.exists():
        st.error(f"Missing distribution file: {p}")
        return pd.DataFrame()
    return pd.read_csv(p)

@st.cache_data
def load_checkpoint_registry() -> List[Dict[str, Any]]:
    p = REPORTS_DIR / "checkpoint_registry.json"
    if not p.exists():
        st.error(f"Missing registry file: {p}")
        return []
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_shared_port_ablation() -> Dict[str, Any]:
    p = REPORTS_DIR / "shared_port_ablation_results.json"
    if not p.exists():
        st.error(f"Missing shared ablation file: {p}")
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_preprocessor_meta() -> Dict[str, Any]:
    p = SCALERS_DIR / "preprocessor_metadata.json"
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def load_confusion_matrix_csv(filename: str) -> Optional[pd.DataFrame]:
    p = CM_DIR / filename
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=0)


def verify_checkpoint_sha256(rel_path: str, expected_sha256: str) -> Tuple[bool, str, int]:
    """Verifies a checkpoint file on disk against expected SHA-256."""
    p = Path(rel_path)
    if not p.exists():
        return False, "File Not Found", 0
    size = p.stat().st_size
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    actual_sha256 = h.hexdigest()
    return (actual_sha256 == expected_sha256), actual_sha256, size


# --- Plotly Visualization Helpers (Dark Theme) ---

def apply_plotly_dark_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#161b22",
        plot_bgcolor="#0d1117",
        font=dict(color="#c9d1d9", family="-apple-system, BlinkMacSystemFont, Segoe UI, Roboto"),
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(
            bgcolor="#161b22",
            bordercolor="#30363d",
            borderwidth=1,
            font=dict(color="#c9d1d9"),
        ),
    )
    fig.update_xaxes(gridcolor="#30363d", zerolinecolor="#30363d")
    fig.update_yaxes(gridcolor="#30363d", zerolinecolor="#30363d")
    return fig


def plot_rmatrix_heatmap(r_matrix: List[List[float]], title: str) -> go.Figure:
    """Plots a 3x3 Continual Learning R-matrix heatmap."""
    arr = np.array(r_matrix) * 100.0
    text_labels = [[f"{val:.2f}%" for val in row] for row in arr]
    tasks = ["Task 1", "Task 2", "Task 3"]

    fig = go.Figure(data=go.Heatmap(
        z=arr,
        x=[f"Eval {t}" for t in tasks],
        y=[f"Trained through {t}" for t in tasks],
        text=text_labels,
        texttemplate="%{text}",
        textfont={"size": 13, "color": "white"},
        colorscale="Blues",
        zmin=60,
        zmax=100,
        colorbar=dict(title="Accuracy (%)", ticksuffix="%"),
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#ffffff")),
        xaxis_title="Held-Out Evaluation Task",
        yaxis_title="Continual Training State",
    )
    return apply_plotly_dark_theme(fig)


def plot_retention_curves(r_matrix_a: List[List[float]], r_matrix_b: List[List[float]], title: str) -> go.Figure:
    """Plots task accuracy retention curves across sequential learning stages."""
    fig = go.Figure()
    stages = ["After Task 1", "After Task 2", "After Task 3"]

    # Task 1 Accuracy across stages
    t1_a = [r_matrix_a[0][0] * 100, r_matrix_a[1][0] * 100, r_matrix_a[2][0] * 100]
    t1_b = [r_matrix_b[0][0] * 100, r_matrix_b[1][0] * 100, r_matrix_b[2][0] * 100]

    # Task 2 Accuracy across stages (trained at stage 2 and 3)
    t2_a = [None, r_matrix_a[1][1] * 100, r_matrix_a[2][1] * 100]
    t2_b = [None, r_matrix_b[1][1] * 100, r_matrix_b[2][1] * 100]

    fig.add_trace(go.Scatter(
        x=stages, y=t1_a, mode="lines+markers", name="Task 1 (Model A - Naive)",
        line=dict(color="#f85149", width=2, dash="dash"), marker=dict(size=8)
    ))
    fig.add_trace(go.Scatter(
        x=stages, y=t1_b, mode="lines+markers", name="Task 1 (Model B - EWC)",
        line=dict(color="#3fb950", width=3), marker=dict(size=8)
    ))
    fig.add_trace(go.Scatter(
        x=stages, y=t2_a, mode="lines+markers", name="Task 2 (Model A - Naive)",
        line=dict(color="#d29922", width=2, dash="dash"), marker=dict(size=8)
    ))
    fig.add_trace(go.Scatter(
        x=stages, y=t2_b, mode="lines+markers", name="Task 2 (Model B - EWC)",
        line=dict(color="#58a6ff", width=3), marker=dict(size=8)
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#ffffff")),
        xaxis_title="Learning Progression",
        yaxis_title="Task Accuracy (%)",
        yaxis=dict(range=[65, 102], ticksuffix="%"),
    )
    return apply_plotly_dark_theme(fig)


def plot_confusion_matrix_heatmap(cm_df: pd.DataFrame, title: str, normalize: bool = False) -> go.Figure:
    """Plots interactive 6-class global confusion matrix heatmap."""
    arr = cm_df.values.astype(float)
    if normalize:
        row_sums = arr.sum(axis=1, keepdims=True)
        arr = np.divide(arr, row_sums, out=np.zeros_like(arr), where=row_sums != 0) * 100.0
        text_labels = [[f"{v:.1f}%" for v in row] for row in arr]
        zmax = 100
        cb_title = "Recall (%)"
    else:
        text_labels = [[f"{int(v):,}" for v in row] for row in arr]
        zmax = np.max(arr)
        cb_title = "Flows"

    fig = go.Figure(data=go.Heatmap(
        z=arr,
        x=CLASSES,
        y=CLASSES,
        text=text_labels,
        texttemplate="%{text}",
        textfont={"size": 11, "color": "white"},
        colorscale="Viridis",
        zmin=0,
        zmax=zmax,
        colorbar=dict(title=cb_title),
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#ffffff")),
        xaxis_title="Predicted Label",
        yaxis_title="True Ground-Truth Label",
        xaxis=dict(tickangle=-30),
    )
    return apply_plotly_dark_theme(fig)


def plot_per_class_f1_bars(per_class_a: Dict[str, Any], per_class_b: Dict[str, Any], title: str) -> go.Figure:
    """Plots comparative per-class F1-scores between Model A and Model B."""
    f1_a = [per_class_a[c]["f1"] for c in CLASSES]
    f1_b = [per_class_b[c]["f1"] for c in CLASSES]

    fig = go.Figure(data=[
        go.Bar(name="Model A (Naive)", x=CLASSES, y=f1_a, marker_color="#f85149"),
        go.Bar(name="Model B (EWC)", x=CLASSES, y=f1_b, marker_color="#3fb950"),
    ])

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#ffffff")),
        xaxis_title="Intrusion Class",
        yaxis_title="F1-Score",
        barmode="group",
        yaxis=dict(range=[0, 1.05]),
        xaxis=dict(tickangle=-25),
    )
    return apply_plotly_dark_theme(fig)


def plot_per_class_recall_bars(per_class_a: Dict[str, Any], per_class_b: Dict[str, Any], title: str) -> go.Figure:
    """Plots comparative per-class Recall between Model A and Model B (highlighting amnesia)."""
    rec_a = [per_class_a[c]["recall"] * 100 for c in CLASSES]
    rec_b = [per_class_b[c]["recall"] * 100 for c in CLASSES]

    fig = go.Figure(data=[
        go.Bar(name="Model A (Naive)", x=CLASSES, y=rec_a, marker_color="#f85149"),
        go.Bar(name="Model B (EWC)", x=CLASSES, y=rec_b, marker_color="#58a6ff"),
    ])

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#ffffff")),
        xaxis_title="Intrusion Class",
        yaxis_title="Recall (%)",
        barmode="group",
        yaxis=dict(range=[0, 105], ticksuffix="%"),
        xaxis=dict(tickangle=-25),
    )
    return apply_plotly_dark_theme(fig)


def plot_distribution_donut(class_counts: Dict[str, int], title: str) -> go.Figure:
    """Plots donut chart for class distributions."""
    labels = list(class_counts.keys())
    values = list(class_counts.values())
    colors = [CLASS_COLORS.get(l, "#58a6ff") for l in labels]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.45,
        marker=dict(colors=colors),
        textinfo="label+percent",
        insidetextorientation="radial",
    )])

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#ffffff")),
        showlegend=True,
    )
    return apply_plotly_dark_theme(fig)

