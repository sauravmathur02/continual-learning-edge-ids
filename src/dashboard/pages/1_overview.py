"""Page 1: Overview and Project Formulation."""

import streamlit as st
from src.dashboard.styling import render_page_header, render_metric_card
from src.dashboard.components import load_phase3_results, load_model_comparison_df

def render_overview_page():
    render_page_header(
        title="Continual Learning Edge Intrusion Detection System",
        subtitle="M.Tech Research Project: Mitigating Catastrophic Forgetting in Sequential Edge Intrusion Detection",
        badges=[
            ("CIC-IDS2017 Benchmark", "blue"),
            ("PyTorch 2.15 (CPU/Edge)", "green"),
            ("Elastic Weight Consolidation (EWC)", "purple"),
            ("Strict Class-Incremental Learning", "amber"),
        ]
    )

    # Top KPI Metrics Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Benchmark Flows", "1,629,225", "Official CIC-IDS2017 Pool", "4 CSV Days", "blue")
    with c2:
        render_metric_card("Target Classes", "6 Classes", "Class-Incremental Sequence", "Fixed Output Dim", "green")
    with c3:
        render_metric_card("Model Parameter Footprint", "20,838", "Edge MLP Architecture", "83.4 KB weights", "purple")
    with c4:
        render_metric_card("EWC Optimal Penalty (λ)", "5,000", "Validation-Tuned", "Fisher Sample 5k", "amber")

    st.markdown("---")

    # Section 1: Problem Formulation
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("📌 Problem Formulation & Research Objective")
        st.markdown("""
        Modern Network Intrusion Detection Systems (NIDS) deployed at the network edge encounter 
        evolving cyber attack vectors over time. Traditional machine learning models suffer from 
        **Catastrophic Forgetting (Amnesia)**: when fine-tuned on newly discovered attack patterns, 
        gradient updates overwrite previously acquired connection representations, completely blinding 
        the model to historical attack vectors.

        **Core Objective:**
        Design, validate, and evaluate an edge-deployable continual learning system utilizing **Elastic Weight 
        Consolidation (EWC)** to continuously learn novel intrusion classes across sequential learning tasks 
        while reducing forgetting of previously learned attacks.
        """)

        st.subheader("🔬 Continual Learning vs. Naive Fine-Tuning")
        st.markdown("""
        - **Model A (Naive Sequential Fine-Tuning):** Optimizes standard Cross-Entropy loss on each sequential task:
          $$\\mathcal{L}_A(\\theta) = \\mathcal{L}_{\\text{CE}}(f(x; \\theta), y)$$
          When trained on Task $t$, unconstrained gradient descent destroys parameter configurations vital for Tasks $1 \\dots t-1$.
        
        - **Model B (Elastic Weight Consolidation - EWC):** Regularizes gradient updates using the empirical diagonal **Fisher Information Matrix** $F$, penalizing modifications to parameters critical for historical tasks:
          $$\\mathcal{L}_B(\\theta) = \\mathcal{L}_{\\text{CE}}(f(x; \\theta), y) + \\sum_{k < t} \\frac{\\lambda}{2} \\sum_i F_{k, ii} (\\theta_i - \\theta_{k, i}^*)^2$$
          Where $\\lambda = 5000.0$ establishes the stiffness of historical synaptic memory protection.
        """)

    with col_right:
        st.subheader("🛡️ The Six Benchmark Intrusion Classes")
        class_table = [
            {"Idx": 0, "Class Name": "BENIGN", "Description": "Normal operational network flows (baseline)", "Task": "All Tasks"},
            {"Idx": 1, "Class Name": "DoS Hulk", "Description": "High-volume HTTP flooding denial-of-service", "Task": "Task 1"},
            {"Idx": 2, "Class Name": "PortScan", "Description": "Reconnaissance port probing & host enumeration", "Task": "Task 2"},
            {"Idx": 3, "Class Name": "DDoS", "Description": "Distributed low-rate / high-rate LOIC flood attack", "Task": "Task 2"},
            {"Idx": 4, "Class Name": "FTP-Patator", "Description": "Authentication brute-force against FTP (port 21)", "Task": "Task 3"},
            {"Idx": 5, "Class Name": "SSH-Patator", "Description": "Authentication brute-force against SSH (port 22)", "Task": "Task 3"},
        ]
        st.dataframe(class_table, use_container_width=True, hide_index=True)

        st.subheader("🧠 IDSNet Architecture (Edge Optimized)")
        st.markdown("""
        - **Model Type:** Multi-Layer Perceptron (MLP) with Layer Normalization
        - **Normalization Strategy:** `nn.LayerNorm` (prevents batch-statistic drift under sequential tasks)
        - **Hidden Dimensions:** $[128, 64, 32]$
        - **Activation & Regularization:** ReLU, Dropout ($p = 0.2$)
        - **Input Layer:** Dynamically derived from preprocessed features:
          - **76 features** (Behavioral flow statistical metrics without Destination Port)
          - **77 features** (Behavioral flow features + Destination Port)
        - **Output Layer:** Exactly 6 unmasked global output logits
        - **Loss:** `nn.CrossEntropyLoss` (Evaluated via unconstrained $\\arg\\max_{c \\in \\{0..5\\}}$)
        """)

    st.markdown("---")
    st.info("💡 **Navigation:** Use the left sidebar to navigate across all 8 research sections, inspect interactive confusion matrices, view Destination Port ablation experiments, and explore live model checkpoints.")

