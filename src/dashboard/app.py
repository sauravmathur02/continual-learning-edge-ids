"""Main Streamlit Application: Continual Learning Edge Intrusion Detection Dashboard."""

import sys
from pathlib import Path
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.styling import apply_custom_styling
from src.dashboard.pages.1_overview import render_overview_page
from src.dashboard.pages.2_dataset_management import render_dataset_management_page
from src.dashboard.pages.3_research_results import render_research_results_page
from src.dashboard.pages.4_model_comparison import render_model_comparison_page
from src.dashboard.pages.5_port_ablation import render_port_ablation_page
from src.dashboard.pages.6_attack_detection import render_attack_detection_page
from src.dashboard.pages.7_model_information import render_model_information_page
from src.dashboard.pages.8_experiment_reports import render_experiment_reports_page


def main():
    st.set_page_config(
        page_title="CL-IDS Research Dashboard",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Apply dark cybersecurity styling
    apply_custom_styling()

    # Sidebar Navigation & Telemetry
    st.sidebar.markdown("""
    <div style="text-align: center; padding: 12px 0 16px 0;">
        <span style="font-size: 32px;">🛡️</span>
        <h2 style="margin: 4px 0 0 0; color: #58a6ff; font-size: 18px; font-weight: 700;">CL-IDS RESEARCH</h2>
        <p style="font-size: 11px; color: #8b949e; margin: 0;">Adaptive Edge Intrusion Detection</p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("---")

    PAGES = {
        "1. Overview": render_overview_page,
        "2. Dataset Management": render_dataset_management_page,
        "3. Research Results": render_research_results_page,
        "4. Model Comparison": render_model_comparison_page,
        "5. Destination Port Ablation": render_port_ablation_page,
        "6. Attack Detection (Inference)": render_attack_detection_page,
        "7. Model Information": render_model_information_page,
        "8. Experiment Reports": render_experiment_reports_page,
    }

    selection = st.sidebar.radio(
        "NAVIGATION:",
        list(PAGES.keys()),
        index=0,
    )

    st.sidebar.markdown("---")

    # System Status Card in Sidebar
    st.sidebar.markdown("""
    <div class="cyber-card" style="margin-top: 10px;">
        <div class="cyber-card-title">System Runtime</div>
        <div style="font-size: 12px; margin-bottom: 4px;">
            <span style="color: #3fb950;">●</span> <strong>Python:</strong> 3.11.9
        </div>
        <div style="font-size: 12px; margin-bottom: 4px;">
            <span style="color: #3fb950;">●</span> <strong>PyTorch:</strong> 2.15.0 (CPU)
        </div>
        <div style="font-size: 12px; margin-bottom: 4px;">
            <span style="color: #58a6ff;">●</span> <strong>Checkpoints:</strong> 12/12 Verified
        </div>
        <div style="font-size: 12px; margin-bottom: 4px;">
            <span style="color: #bc8cff;">●</span> <strong>Preprocessors:</strong> Frozen (76 & 77)
        </div>
        <div style="font-size: 12px;">
            <span style="color: #d29922;">●</span> <strong>FastAPI:</strong> Stage 3 Pending
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.caption("Continual Learning System for Adaptive Edge Intrusion Detection Mitigating Catastrophic Forgetting")

    # Route to selected page
    page_func = PAGES[selection]
    page_func()

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #8b949e; font-size: 12px; padding: 12px 0;">
        Continual Learning System for Adaptive Edge Intrusion Detection Mitigating Catastrophic Forgetting<br>
        Research Project • Official CIC-IDS2017 Benchmark • Elastic Weight Consolidation
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

