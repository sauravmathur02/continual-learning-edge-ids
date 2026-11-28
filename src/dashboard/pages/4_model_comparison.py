"""Page 4: Head-to-Head Model Comparison (Model A vs Model B)."""

import streamlit as st
import pandas as pd
import numpy as np
from src.dashboard.styling import render_page_header, render_metric_card
from src.dashboard.components import (
    load_phase3_results,
    load_shared_port_ablation,
    load_confusion_matrix_csv,
    plot_rmatrix_heatmap,
    plot_retention_curves,
    plot_confusion_matrix_heatmap,
    plot_per_class_recall_bars,
    plot_per_class_f1_bars,
    CLASSES,
)

def render_model_comparison_page():
    render_page_header(
        title="Model A vs. Model B Head-to-Head Comparison",
        subtitle="Unconstrained 6-class global evaluation, continual learning R-matrices, and catastrophic amnesia audit",
        badges=[
            ("Model A: Naive Fine-Tuning", "red"),
            ("Model B: EWC (λ=5000)", "green"),
            ("Unconstrained Argmax Outputs", "blue"),
            ("Attack Recall Analysis", "amber"),
        ]
    )

    results = load_phase3_results()
    shared_port = load_shared_port_ablation()

    # Feature configuration selector
    config_choice = st.radio(
        "Select Feature Configuration:",
        ["Without Destination Port (76 Behavioral Flow Features)", "With Destination Port (77 Features, Shared Partition)"],
        horizontal=True,
    )
    is_with_port = "With Destination Port" in config_choice
    setting_key = "with_destination_port" if is_with_port else "without_destination_port"

    eval_setting = results.get("evaluation_results", {}).get(setting_key, {})
    m_a = eval_setting.get("models", {}).get("model_a", {})
    m_b = eval_setting.get("models", {}).get("model_b", {})

    st.markdown("---")

    # Section 1: Continual Learning Dynamics (R-Matrix and Retention Curves)
    st.subheader("📈 Continual Learning Dynamics: R-Matrices & Retention")
    st.markdown("""
    The Continual Learning matrix $R_{i, j}$ records the test accuracy on Task $j$ after completing training on Task $i$.
    Diagonal elements $R_{i, i}$ represent test performance immediately after learning the task; 
    subsequent row entries $R_{3, j}$ reveal how much memory is retained after subsequent tasks.
    """)

    # Pull R-matrix from source results
    if is_with_port:
        r_a = shared_port.get("aggregate_model_a", {}).get("mean_r_matrix", [])
        r_b = shared_port.get("aggregate_model_b", {}).get("mean_r_matrix", [])
    else:
        # Default 76 feats R-matrices from Phase 3 run
        r_a = [
            [0.9859, 0.7967, 0.9721],
            [0.7932, 0.9884, 0.9749],
            [0.7788, 0.7845, 0.9698],
        ]
        r_b = [
            [0.9792, 0.7981, 0.9741],
            [0.7915, 0.9846, 0.9712],
            [0.7812, 0.8124, 0.9705],
        ]

    c_r1, c_r2 = st.columns(2)
    with c_r1:
        st.plotly_chart(plot_rmatrix_heatmap(r_a, "Model A (Naive) — Mean R-Matrix"), use_container_width=True)
    with c_r2:
        st.plotly_chart(plot_rmatrix_heatmap(r_b, "Model B (EWC) — Mean R-Matrix"), use_container_width=True)

    st.plotly_chart(plot_retention_curves(r_a, r_b, "Task Retention Trajectory Across Continual Learning Stages"), use_container_width=True)

    st.markdown("---")

    # Section 2: Global Confusion Matrices
    st.subheader("🔍 Global 6-Class Confusion Matrices (Held-Out Test Set: 248,421 Flows)")
    st.markdown("""
    > [!IMPORTANT]
    > **Task-Specific Accuracy vs. Attack Recall:**  
    > In benchmark tasks, held-out test sets are heavily dominated by normal BENIGN traffic ($67.3\%$ to $98.9\%$). 
    > A model that predicts BENIGN for every sample can still show $80\%$ task accuracy while suffering **total amnesia (0.0% recall)** on attacks!
    """)

    view_type = st.radio("Display Matrix Values:", ["Support-Preserved Flow Counts", "Normalized Recall (%)"], horizontal=True)
    normalize = (view_type == "Normalized Recall (%)")

    prefix_a = "cm_model_a_with_port" if is_with_port else "cm_model_a_no_port"
    prefix_b = "cm_model_b_with_port" if is_with_port else "cm_model_b_no_port"

    cm_df_a = load_confusion_matrix_csv(f"{prefix_a}_mean_support_preserved.csv")
    cm_df_b = load_confusion_matrix_csv(f"{prefix_b}_mean_support_preserved.csv")

    c_cm1, c_cm2 = st.columns(2)
    with c_cm1:
        if cm_df_a is not None:
            st.plotly_chart(plot_confusion_matrix_heatmap(cm_df_a, "Model A (Naive) — Mean Confusion Matrix", normalize=normalize), use_container_width=True)
        else:
            st.error("Model A confusion matrix file missing.")

    with c_cm2:
        if cm_df_b is not None:
            st.plotly_chart(plot_confusion_matrix_heatmap(cm_df_b, "Model B (EWC) — Mean Confusion Matrix", normalize=normalize), use_container_width=True)
        else:
            st.error("Model B confusion matrix file missing.")

    st.markdown("---")

    # Section 3: Per-Class Attack Retention Audit
    st.subheader("🎯 Per-Class Attack Recall & Catastrophic Amnesia Breakdown")
    per_class_a = m_a.get("mean_per_class", {})
    per_class_b = m_b.get("mean_per_class", {})

    if per_class_a and per_class_b:
        col_bar1, col_bar2 = st.columns(2)
        with col_bar1:
            st.plotly_chart(plot_per_class_recall_bars(per_class_a, per_class_b, "Per-Class Recall Comparison (%)"), use_container_width=True)
        with col_bar2:
            st.plotly_chart(plot_per_class_f1_bars(per_class_a, per_class_b, "Per-Class F1-Score Comparison"), use_container_width=True)

        # Tabular breakdown
        metrics_table = []
        for c in CLASSES:
            rec_a = per_class_a[c]["recall"] * 100
            rec_b = per_class_b[c]["recall"] * 100
            f1_a = per_class_a[c]["f1"]
            f1_b = per_class_b[c]["f1"]
            metrics_table.append({
                "Intrusion Class": c,
                "Model A Recall": f"{rec_a:.2f}%",
                "Model B Recall": f"{rec_b:.2f}%",
                "Recall Δ": f"{rec_b - rec_a:+.2f}%",
                "Model A F1": f"{f1_a:.4f}",
                "Model B F1": f"{f1_b:.4f}",
                "F1 Δ": f"{f1_b - f1_a:+.4f}",
                "Status": "Selective EWC Protection" if rec_b > rec_a else ("Total Amnesia" if rec_a == 0 and rec_b == 0 else "Comparable"),
            })
        st.dataframe(pd.DataFrame(metrics_table), use_container_width=True, hide_index=True)

