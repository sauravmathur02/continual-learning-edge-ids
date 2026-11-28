"""Page 2: Dataset Management and Integrity Provenance."""

import streamlit as st
import pandas as pd
from src.dashboard.styling import render_page_header, render_metric_card
from src.dashboard.components import (
    load_phase3_results,
    load_class_distribution_df,
    plot_distribution_donut,
)

def render_dataset_management_page():
    render_page_header(
        title="Dataset Management & Integrity Provenance",
        subtitle="Verification of official CIC-IDS2017 raw archives, immutable partitions, and feature-hash grouping",
        badges=[
            ("4 Benchmark CSV Days", "blue"),
            ("1,629,225 Network Flows", "green"),
            ("Zero Train/Test Contamination", "purple"),
            ("Class-Incremental Ordering", "amber"),
        ]
    )

    results = load_phase3_results()
    dist_df = load_class_distribution_df()
    raw_files = results.get("raw_files", {})
    partitions = results.get("partitions", {}).get("without_destination_port", {})

    # Top Metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Benchmark Pool", "1,629,225", "Unified Across 4 Days", "100%", "blue")
    with c2:
        render_metric_card("Global Training Set", "1,131,592", "Task 1, 2, 3 Slices", "69.46%", "green")
    with c3:
        render_metric_card("Global Validation Set", "249,212", "Frozen Tuning Set", "15.30%", "amber")
    with c4:
        render_metric_card("Held-Out Test Set", "248,421", "Fixed Evaluation Set", "15.25%", "purple")

    st.markdown("---")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("📊 Class Distribution Across Immutable Partitions")
        if not dist_df.empty:
            settings_avail = dist_df["Setting"].unique().tolist()
            sel_setting = st.selectbox("Partition Setting View:", settings_avail, index=0)
            sub_df = dist_df[dist_df["Setting"] == sel_setting].drop(columns=["Setting"]).copy()

            format_dict = {
                "Total_Pool": "{:,}",
                "Global_Train": "{:,}",
                "Global_Val": "{:,}",
                "Global_Test": "{:,}",
                "Task_1_Train": "{:,}",
                "Task_2_Train": "{:,}",
                "Task_3_Train": "{:,}",
            }
            st.dataframe(
                sub_df.style.format(format_dict),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning("Distribution table not found.")

        st.markdown("""
        **Partition Verification Check:**
        $$\\text{Train } (1,131,592) + \\text{Val } (249,212) + \\text{Test } (248,421) = 1,629,225 \\quad (\\text{Exact Sum Match})$$
        """)

    with col2:
        st.subheader("🍩 Benchmark Class Composition")
        if not dist_df.empty:
            active_df = dist_df[dist_df["Setting"] == "without_destination_port"]
            counts = dict(zip(active_df["Class"], active_df["Total_Pool"]))
            fig_donut = plot_distribution_donut(counts, "Benchmark Pool Class Distribution")
            st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown("---")

    st.subheader("🛡️ Scientific Rigor: Data Leakage Elimination & Group Hashing")
    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("""
        #### 1. Feature-Vector Group Hashing
        - Network intrusion detection datasets contain identical repeated flow observations (e.g., repeated heartbeats or identical attack bursts).
        - If identical feature vectors are randomly divided between train and test sets, the model memorizes test instances, producing **artificially inflated evaluation metrics**.
        - **Implementation:** pandas-generated 64-bit row hashes (`hash_pandas_object(sub_df, index=False)`) group identical feature vectors into unique feature groups. Entire groups are assigned atomically to either Train, Validation, or Test. Cryptographic SHA-256 digests verify manifest and file integrity.
        - **Leakage Audit:** Content-hash overlap between Training and Held-Out Test sets is **strictly 0**.
        """)

    with c_right:
        st.markdown("""
        #### 2. Disjoint BENIGN Training Slicing
        - Normal `BENIGN` traffic appears in every task (Task 1: DoS Hulk, Task 2: PortScan/DDoS, Task 3: Patator).
        - If the exact same BENIGN flows were trained across multiple tasks, the network would continually re-encounter them, artificially shielding them from catastrophic forgetting.
        - **Implementation:** The 765,515 training `BENIGN` flows are partitioned into **three disjoint slices** ($B_1=305,460, B_2=230,028, B_3=230,027$).
        - **Task-Train Overlap:** Hash overlap between Task 1, 2, and 3 training sets is **strictly 0**.
        """)

    st.markdown("---")

    st.subheader("📁 Raw Dataset Files & Provenance Manifest")
    st.markdown("""
    > [!IMPORTANT]
    > **Class-Incremental vs. Chronological Evaluation:**  
    > The official Canadian Institute for Cybersecurity `MachineLearningCSV` archive strips raw timestamps, Flow IDs, and IP addresses. 
    > Consequently, the task sequence (Task 1: Wednesday, Task 2: Friday, Task 3: Tuesday) represents **Class-Incremental Learning**, 
    > not an uncalibrated chronological stream.
    """)

    manifest_rows = []
    for fname, fmeta in raw_files.items():
        manifest_rows.append({
            "CSV Filename": fname,
            "Size (MB)": f"{fmeta.get('size_bytes', 0) / (1024 * 1024):.2f} MB",
            "SHA-256 Digest": fmeta.get("sha256", "N/A"),
        })
    if manifest_rows:
        st.dataframe(pd.DataFrame(manifest_rows), use_container_width=True, hide_index=True)
    st.caption(f"Dataset Manifest Hash: `{results.get('dataset_manifest_hash', 'N/A')}`")
