"""Page 5: Destination Port Ablation Study & Shortcut Learning Analysis."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.dashboard.styling import render_page_header, render_metric_card
from src.dashboard.components import load_phase3_results, load_model_comparison_df, apply_plotly_dark_theme

def render_port_ablation_page():
    render_page_header(
        title="Destination Port Ablation & Shortcut Learning Analysis",
        subtitle="Comparing pure behavioral statistical features (76) vs. network port inclusion (77) on 248,421 shared test flows",
        badges=[
            ("Shared Test Partition: 248,421", "blue"),
            ("Behavioral (76 feats)", "green"),
            ("With Port (77 feats)", "amber"),
            ("Ablation Sensitivity", "purple"),
        ]
    )

    results = load_phase3_results()
    comp_df = load_model_comparison_df()

    st.subheader("📊 Reconciled Master Comparison Across Feature Sets")
    st.markdown("""
    Under the **Shared Partition Protocol**, both 76-feature and 77-feature models evaluate on the 
    **exact same 248,421 held-out test flows** and **1,131,592 training flows**.
    """)

    if not comp_df.empty:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Side-by-side KPI comparison
    st.subheader("⚖️ Side-by-Side Impact of Destination Port Inclusion")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### Average Task Accuracy ($A_3$)")
        render_metric_card("Without Port (76 Feats)", "Model A: 80.23% | Model B: 79.29%", "Behavioral Flow Only", "Baseline", "blue")
        render_metric_card("With Port (77 Feats)", "Model A: 85.10% | Model B: 85.87%", "Includes Destination Port", "+5.58% to +6.58%", "green")

    with col2:
        st.markdown("#### Catastrophic Forgetting ($F$)")
        render_metric_card("Without Port (76 Feats)", "Model A: 24.04% | Model B: 23.76%", "Task 1 & 2 Degradation", "Baseline", "red")
        render_metric_card("With Port (77 Feats)", "Model A: 19.92% | Model B: 17.94%", "Significant Amnesia Reduction", "-4.12% to -5.82%", "green")

    with col3:
        st.markdown("#### Global Macro-F1 ($\\overline{\\text{F1}}$)")
        render_metric_card("Without Port (76 Feats)", "Model A: 0.1987 | Model B: 0.2389", "Averaged across 3 seeds", "Baseline", "amber")
        render_metric_card("With Port (77 Feats)", "Model A: 0.2479 | Model B: 0.2942", "Substantial F1 Boost", "+23.1% to +24.8%", "green")

    st.markdown("---")

    # Visual Bar Chart Comparison
    st.subheader("📈 Visual Comparison: Behavioral (76) vs. Port-Augmented (77)")
    fig = go.Figure(data=[
        go.Bar(
            name="Without Destination Port (76 feats)",
            x=["Avg Task Accuracy", "Catastrophic Forgetting", "Global Accuracy", "Macro-F1 (x100)"],
            y=[79.29, 23.76, 63.43, 23.89],
            marker_color="#388bfd",
        ),
        go.Bar(
            name="With Destination Port (77 feats, Shared)",
            x=["Avg Task Accuracy", "Catastrophic Forgetting", "Global Accuracy", "Macro-F1 (x100)"],
            y=[85.87, 17.94, 68.98, 29.42],
            marker_color="#2ea043",
        ),
    ])
    fig.update_layout(
        title=dict(text="Model B (EWC) Performance Shift: Behavioral vs. Port-Augmented", font=dict(size=16, color="#ffffff")),
        barmode="group",
        yaxis=dict(title="Score (%)", range=[0, 100], ticksuffix="%"),
    )
    st.plotly_chart(apply_plotly_dark_theme(fig), use_container_width=True)

    st.markdown("---")

    # Security Analysis: Port-Based Shortcut Learning
    st.subheader("⚠️ Critical Security Analysis: Port-Based Shortcut Learning")
    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("""
        #### Why Destination Port Improves Metrics:
        - Network attacks often target specific service ports (e.g. DoS Hulk targets port 80/443; FTP-Patator targets port 21; SSH-Patator targets port 22).
        - PortScan attacks scan sequential port ranges, while DDoS floods target ephemeral or reflection ports.
        - Including `Destination Port` provides the neural network with an orthogonal, highly separable feature that allows it to quickly cluster flows by service type.
        """)

    with c_right:
        st.markdown("""
        #### The Vulnerability of Shortcut Learning:
        - **Adversarial Port Hopping:** Attackers can easily bypass port-dependent detection by tunneling malicious payloads over standard web ports (80/443) or running SSH on alternative ports (e.g., port 2222).
        - **Topological Generalization:** A model trained with Destination Port may perform poorly if deployed in an enterprise environment where services reside on non-standard ports.
        - **Conclusion:** While 77-feature models yield higher academic benchmark scores, the **76-feature behavioral model provides the robust defense** against port-evasion tactics.
        """)

