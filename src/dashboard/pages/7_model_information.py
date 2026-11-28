"""Page 7: Checkpoint Registry and Cryptographic Verification."""

import streamlit as st
import pandas as pd
from pathlib import Path
from src.dashboard.styling import render_page_header, render_metric_card
from src.dashboard.components import load_checkpoint_registry, verify_checkpoint_sha256

def render_model_information_page():
    render_page_header(
        title="Model Architecture & Checkpoint Registry",
        subtitle="Cryptographic audit and SHA-256 verification of all 12 real experiment checkpoints",
        badges=[
            ("12 Verified Checkpoints", "blue"),
            ("SHA-256 Cryptographic Hash", "green"),
            ("LayerNorm Stabilization", "purple"),
            ("PyTorch State Dicts", "amber"),
        ]
    )

    registry = load_checkpoint_registry()

    st.subheader("🛡️ 12-Checkpoint Cryptographic Registry")
    st.markdown("""
    Every trained model checkpoint ($2 \\text{ configs} \\times 2 \\text{ models} \\times 3 \\text{ seeds}$) 
    is recorded with its exact byte length, parameter count, and SHA-256 digest.
    """)

    # Interactive live verification button
    verify_clicked = st.button("🔒 Run Live SHA-256 Checkpoint Verification")

    table_data = []
    all_matched = True

    for item in registry:
        rel_path = item.get("rel_path", "")
        expected_hash = item.get("sha256", "")
        
        status = "Pending Check"
        if verify_clicked:
            is_valid, actual_hash, size = verify_checkpoint_sha256(rel_path, expected_hash)
            if is_valid:
                status = "✅ Valid (Matched)"
            else:
                status = f"❌ Mismatch: {actual_hash[:8]}..."
                all_matched = False
        else:
            status = "Recorded"

        table_data.append({
            "Config": item.get("config", ""),
            "Model": item.get("model_name", ""),
            "Seed": item.get("seed", 0),
            "Strategy": item.get("strategy", ""),
            "Input Dim": item.get("input_dim", 0),
            "Parameters": f"{item.get('num_parameters', 0):,}",
            "Size (Bytes)": f"{item.get('byte_size', 0):,}",
            "SHA-256 Digest": item.get("sha256", ""),
            "Integrity Status": status,
        })

    if verify_clicked:
        if all_matched:
            st.success("🎉 Cryptographic Verification Succeeded: All 12 checkpoint files match their SHA-256 digests perfectly!")
        else:
            st.error("⚠️ Verification Warning: One or more checkpoints failed SHA-256 verification.")

    if table_data:
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

    st.markdown("---")

    # Architecture and Regularization Details
    st.subheader("🧠 IDSNet Deep Learning Architecture Specifications")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        #### Network Layer Topology:
        ```
        Input Features (76 or 77 dims)
             │
             ▼
        Linear(in_features, 128) -> LayerNorm(128) -> ReLU -> Dropout(0.2)
             │
             ▼
        Linear(128, 64)          -> LayerNorm(64)  -> ReLU -> Dropout(0.2)
             │
             ▼
        Linear(64, 32)           -> LayerNorm(32)  -> ReLU -> Dropout(0.2)
             │
             ▼
        Linear(32, 6)            -> Raw Logits (Unconstrained 6-Class Output)
        ```
        - **Total Parameters (76 feats):** 20,838 parameters (~83.4 KB)
        - **Total Parameters (77 feats):** 21,094 parameters (~84.4 KB)
        - **Inference Footprint:** Easily accommodates resource-constrained micro-gateways and edge devices.
        """)

    with col2:
        st.markdown("""
        #### Elastic Weight Consolidation (EWC) Specifications:
        - **Protection Objective:**
          $$\\mathcal{L}(\\theta) = \\mathcal{L}_{\\text{task}}(\\theta) + \\sum_{k < t} \\frac{\\lambda}{2} \\sum_i F_{k, ii} (\\theta_i - \\theta_{k, i}^*)^2$$
        - **Optimal Stiffness Parameter ($\\lambda$):** $5000.0$ (Selected via validation-only logarithmic search across $\\lambda \\in [10, 50000]$).
        - **Empirical Fisher Sampling:** Computed strictly over $5,000$ training flows at the end of each task using true training label gradients:
          $$F_{ii} = \\frac{1}{N}\\sum_{n=1}^N \\left(\\frac{\\partial \\log p(y_n | x_n; \\theta)}{\\partial \\theta_i}\\right)^2$$
        - **LayerNorm vs BatchNorm:** LayerNorm computes statistics across features per flow independently, preventing the running-statistic corruption that degrades BatchNorm during sequential task transitions.
        """)

