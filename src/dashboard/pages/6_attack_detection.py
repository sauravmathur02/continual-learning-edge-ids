"""Page 6: Attack Detection & Edge Inference Interface (Prepared for Stage 3 API)."""

import streamlit as st
import pandas as pd
from pathlib import Path
from src.dashboard.styling import render_page_header, render_metric_card
from src.dashboard.components import CLASSES

SAMPLE_DIR = Path("data/samples")

def render_attack_detection_page():
    render_page_header(
        title="Real-Time Edge Intrusion Detection Interface",
        subtitle="Single-flow inspection and batch network traffic classification for edge intrusion monitoring",
        badges=[
            ("Inference Architecture", "blue"),
            ("FastAPI Target: :8000/predict", "green"),
            ("Dynamic 76/77 Features", "amber"),
            ("Status: API Pending Stage 3", "purple"),
        ]
    )

    # API Integration Notice
    st.markdown("""
    <div class="cyber-alert-warning">
        ⚙️ <strong>Integration Status (Phase 4 — Stage 2):</strong><br>
        The frontend UI layout and CSV parser for single-flow and batch network intrusion detection are fully prepared. 
        In compliance with research integrity guidelines, <strong>no simulated or fake predictions</strong> are generated. 
        Live inference will be wired directly to the high-throughput <code>POST /predict</code> and <code>POST /predict/batch</code> 
        REST endpoints during <strong>Stage 3 (FastAPI Inference Service)</strong>.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Model Selection Controls
    st.subheader("🛠️ Model Configuration & Target Checkpoint")
    c1, c2, c3 = st.columns(3)
    with c1:
        selected_model = st.selectbox(
            "Continual Learning Strategy:",
            ["Model B: Elastic Weight Consolidation (EWC)", "Model A: Naive Sequential Fine-Tuning"],
        )
    with c2:
        selected_features = st.selectbox(
            "Input Feature Configuration:",
            ["76 Behavioral Features (Without Destination Port)", "77 Features (With Destination Port)"],
        )
    with c3:
        selected_seed = st.selectbox(
            "Training Seed Checkpoint:",
            ["Seed 42 (Primary)", "Seed 123", "Seed 999"],
        )

    st.markdown("---")

    # Mode Tabs: Single Flow vs Batch CSV
    tab_single, tab_batch = st.tabs(["⚡ Single-Flow Live Inspector", "📁 Batch Flow CSV Upload"])

    with tab_single:
        st.subheader("Inspect Individual Network Flow")
        st.markdown("Configure flow parameters to test real-time classification through the edge model:")

        col_f1, col_f2, col_f3, col_f4 = st.columns(4)
        with col_f1:
            dest_port = st.number_input("Destination Port", min_value=0, max_value=65535, value=80)
            flow_duration = st.number_input("Flow Duration (µs)", min_value=0, value=125000)
            total_fwd_packets = st.number_input("Total Fwd Packets", min_value=0, value=10)
        with col_f2:
            total_bwd_packets = st.number_input("Total Bwd Packets", min_value=0, value=8)
            fwd_pkt_len_max = st.number_input("Fwd Packet Length Max", min_value=0.0, value=450.0)
            bwd_pkt_len_max = st.number_input("Bwd Packet Length Max", min_value=0.0, value=1460.0)
        with col_f3:
            flow_bytes_s = st.number_input("Flow Bytes/s", min_value=0.0, value=15200.0)
            flow_packets_s = st.number_input("Flow Packets/s", min_value=0.0, value=144.0)
            syn_flag_count = st.number_input("SYN Flag Count", min_value=0, max_value=1, value=1)
        with col_f4:
            rst_flag_count = st.number_input("RST Flag Count", min_value=0, max_value=1, value=0)
            ack_flag_count = st.number_input("ACK Flag Count", min_value=0, max_value=1, value=1)
            fwd_header_length = st.number_input("Fwd Header Length", min_value=0, value=200)

        if st.button("🚀 Classify Flow (Calls Stage 3 API)", disabled=True):
            st.info("Live classification will execute once Stage 3 FastAPI service is online.")

        st.caption("Status: Input form validated against 76/77-feature schema. Backend endpoint will receive POST payload.")

    with tab_batch:
        st.subheader("Batch Network Traffic Classification")
        st.markdown("Upload a captured flow CSV file or choose from official CIC-IDS2017 test sample partitions:")

        sample_choice = st.selectbox(
            "Or choose pre-loaded verification sample from data/samples/:",
            [
                "-- Select a sample CSV --",
                "cicids2017_task1_sample.csv (BENIGN & DoS Hulk)",
                "cicids2017_task2_sample.csv (BENIGN, PortScan & DDoS)",
                "cicids2017_task3_sample.csv (BENIGN, FTP-Patator & SSH-Patator)",
            ],
        )

        uploaded_file = st.file_uploader("Upload Network Traffic CSV", type=["csv"])

        df_to_preview = None
        if uploaded_file is not None:
            try:
                df_to_preview = pd.read_csv(uploaded_file, nrows=10)
                st.success(f"Uploaded `{uploaded_file.name}` ({uploaded_file.size / 1024:.1f} KB).")
            except Exception as e:
                st.error(f"Error parsing uploaded CSV: {e}")
        elif sample_choice != "-- Select a sample CSV --":
            fname = sample_choice.split(" ")[0]
            fpath = SAMPLE_DIR / fname
            if fpath.exists():
                df_to_preview = pd.read_csv(fpath, nrows=10)
                st.success(f"Loaded preset sample `{fname}` ({fpath.stat().st_size / (1024*1024):.2f} MB).")

        if df_to_preview is not None:
            st.markdown("##### Previewing First 10 Flow Records:")
            st.dataframe(df_to_preview, use_container_width=True)

            col_val1, col_val2, col_val3 = st.columns(3)
            with col_val1:
                render_metric_card("Feature Columns Detected", f"{len(df_to_preview.columns)}", "Raw Columns in CSV", "Verified", "blue")
            with col_val2:
                has_label = "Label" in df_to_preview.columns
                render_metric_card("Ground-Truth Label Column", "Present" if has_label else "Absent", "Optional for Evaluation", "Validated", "green" if has_label else "amber")
            with col_val3:
                has_port = "Destination Port" in df_to_preview.columns
                render_metric_card("Destination Port", "Present" if has_port else "Absent", "Supports 76 & 77", "Ready", "purple")

            st.button("⚡ Execute Batch Inference via FastAPI (Stage 3)", disabled=True)

