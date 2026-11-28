"""Page 8: Experiment Reports Viewer and Artifact Downloads."""

import streamlit as st
import pandas as pd
from pathlib import Path
from src.dashboard.styling import render_page_header

REPORTS_DIR = Path("experiments/reports")

def render_experiment_reports_page():
    render_page_header(
        title="Experiment Reports & Research Artifacts",
        subtitle="Downloadable research provenance files, audit reports, confusion matrices, and benchmark summaries",
        badges=[
            ("CSV / JSON / Markdown", "blue"),
            ("Cryptographically Certified", "green"),
            ("Direct File Downloads", "purple"),
            ("Reproducibility Vault", "amber"),
        ]
    )

    st.subheader("📥 Direct Download of Certified Research Artifacts")
    st.markdown("All research deliverables generated during Phase 3 are available for independent validation:")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        p_comp = REPORTS_DIR / "corrected_model_comparison.csv"
        if p_comp.exists():
            with open(p_comp, "rb") as f:
                st.download_button("📊 Model Comparison CSV", data=f.read(), file_name="corrected_model_comparison.csv", mime="text/csv")
        p_dist = REPORTS_DIR / "corrected_class_distribution.csv"
        if p_dist.exists():
            with open(p_dist, "rb") as f:
                st.download_button("📈 Class Distribution CSV", data=f.read(), file_name="corrected_class_distribution.csv", mime="text/csv")

    with c2:
        p_p3 = REPORTS_DIR / "corrected_phase3_results.json"
        if p_p3.exists():
            with open(p_p3, "rb") as f:
                st.download_button("📦 Full Provenance JSON", data=f.read(), file_name="corrected_phase3_results.json", mime="application/json")
        p_reg = REPORTS_DIR / "checkpoint_registry.json"
        if p_reg.exists():
            with open(p_reg, "rb") as f:
                st.download_button("🔒 Checkpoint Registry JSON", data=f.read(), file_name="checkpoint_registry.json", mime="application/json")

    with c3:
        p_port = REPORTS_DIR / "shared_port_ablation_results.json"
        if p_port.exists():
            with open(p_port, "rb") as f:
                st.download_button("⚖️ Shared Ablation JSON", data=f.read(), file_name="shared_port_ablation_results.json", mime="application/json")
        p_dup = REPORTS_DIR / "duplicate_reconciliation_report.json"
        if p_dup.exists():
            with open(p_dup, "rb") as f:
                st.download_button("🔍 Duplicate Audit JSON", data=f.read(), file_name="duplicate_reconciliation_report.json", mime="application/json")

    with c4:
        p_rep = REPORTS_DIR / "phase3_final_closure_report.md"
        if p_rep.exists():
            with open(p_rep, "rb") as f:
                st.download_button("📑 Final Closure Report MD", data=f.read(), file_name="phase3_final_closure_report.md", mime="text/markdown")
        p_audit = REPORTS_DIR / "phase3_integrity_audit.md"
        if p_audit.exists():
            with open(p_audit, "rb") as f:
                st.download_button("📑 Integrity Audit Report MD", data=f.read(), file_name="phase3_integrity_audit.md", mime="text/markdown")

    st.markdown("---")

    # Interactive Report Viewer
    st.subheader("📑 Interactive Research Report Viewer")
    report_to_view = st.selectbox(
        "Select Report to Inspect:",
        [
            "Phase 3 Final Closure Report (phase3_final_closure_report.md)",
            "Phase 3 Integrity Audit Report (phase3_integrity_audit.md)",
            "Real Continual Learning Report (phase3_real_continual_learning_report.md)",
            "Dataset Integrity Audit Report (final_dataset_integrity_audit_report.md)",
        ]
    )

    filename_map = {
        "Phase 3 Final Closure Report (phase3_final_closure_report.md)": "phase3_final_closure_report.md",
        "Phase 3 Integrity Audit Report (phase3_integrity_audit.md)": "phase3_integrity_audit.md",
        "Real Continual Learning Report (phase3_real_continual_learning_report.md)": "phase3_real_continual_learning_report.md",
        "Dataset Integrity Audit Report (final_dataset_integrity_audit_report.md)": "final_dataset_integrity_audit_report.md",
    }

    selected_filename = filename_map.get(report_to_view)
    target_path = REPORTS_DIR / selected_filename

    if target_path.exists():
        with open(target_path, "r", encoding="utf-8") as f:
            content = f.read()
        st.markdown(f"**Viewing: `{selected_filename}`** ({len(content):,} characters)")
        with st.expander("Expand to Read Full Document", expanded=True):
            st.markdown(content)
    else:
        st.error(f"Report file `{selected_filename}` not found at `{target_path}`.")

