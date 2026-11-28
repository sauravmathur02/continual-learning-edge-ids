"""Page 3: Continual Learning Research Results."""

import streamlit as st
import pandas as pd
import numpy as np
from src.dashboard.styling import render_page_header, render_metric_card
from src.dashboard.components import load_phase3_results, load_model_comparison_df

def render_research_results_page():
    render_page_header(
        title="Continual Learning Benchmark Results",
        subtitle="Empirical evaluation across 3 seeds on the 248,421 held-out test distribution",
        badges=[
            ("Seeds: 42, 123, 999", "blue"),
            ("Unconstrained 6-Class Outputs", "green"),
            ("Paired Statistical Testing", "purple"),
            ("Exploratory Inference (N=3)", "amber"),
        ]
    )

    results = load_phase3_results()
    comp_df = load_model_comparison_df()

    st.subheader("📋 Primary Benchmark Comparison Table")
    st.markdown("""
    All metrics are computed on the **identical 248,421 held-out test flows** across 3 independent random seeds 
    (mean ± sample standard deviation).
    """)

    if not comp_df.empty:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    else:
        st.warning("Comparison dataframe not loaded.")

    st.markdown("---")

    # Metrics Breakdown: 76 Features vs 77 Features
    st.subheader("🔬 Deep-Dive: Setting 1 — Without Destination Port (76 Behavioral Flow Features)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Model A Avg Acc", "80.23% ± 0.74%", "Naive Sequential", "Baseline", "red")
        render_metric_card("Model B Avg Acc", "79.29% ± 2.06%", "EWC (λ=5000)", "-0.94% (N.S.)", "blue")
    with c2:
        render_metric_card("Model A Forgetting", "24.04% ± 0.96%", "Task 1 & 2 Amnesia", "Baseline", "red")
        render_metric_card("Model B Forgetting", "23.76% ± 2.21%", "EWC (λ=5000)", "-0.28% reduction", "green")
    with c3:
        render_metric_card("Model A Global Acc", "62.64% ± 0.57%", "Unconstrained 6-Class", "Baseline", "red")
        render_metric_card("Model B Global Acc", "63.43% ± 1.60%", "EWC (λ=5000)", "+0.79% gain", "green")
    with c4:
        render_metric_card("Model A Macro-F1", "0.1987 ± 0.003", "Mean of Per-Seed F1", "Baseline", "red")
        render_metric_card("Model B Macro-F1", "0.2389 ± 0.029", "EWC (λ=5000)", "+20.2% Rel Gain", "green")

    st.markdown("---")

    st.subheader("🎲 Individual Seed Traces & Paired Statistical Differences")
    st.markdown("""
    > [!WARNING]
    > **Statistical Power Caveat (N=3 Seeds):**  
    > Multi-seed continual learning benchmarks with $N=3$ random seeds provide exactly $df = 2$ degrees of freedom. 
    > While paired $t$-tests are reported for transparency, asymptotic hypothesis testing has limited power with small samples. 
    > True scientific evaluation requires inspecting individual paired differences ($\Delta = \text{Model B} - \text{Model A}$).
    """)

    # Paired differences table for 76 features
    seed_data_76 = [
        {"Seed": 42, "Model A Acc": "62.68%", "Model B Acc": "63.85%", "Δ Acc": "+1.17%", "Model A F1": "0.1992", "Model B F1": "0.2377", "Δ Macro-F1": "+0.0385", "Model A Fgt": "24.51%", "Model B Fgt": "23.36%", "Δ Fgt": "-1.15%"},
        {"Seed": 123, "Model A Acc": "63.14%", "Model B Acc": "61.64%", "Δ Acc": "-1.50%", "Model A F1": "0.2011", "Model B F1": "0.2103", "Δ Macro-F1": "+0.0092", "Model A Fgt": "22.94%", "Model B Fgt": "26.22%", "Δ Fgt": "+3.28%"},
        {"Seed": 999, "Model A Acc": "62.10%", "Model B Acc": "64.79%", "Δ Acc": "+2.69%", "Model A F1": "0.1958", "Model B F1": "0.2688", "Δ Macro-F1": "+0.0730", "Model A Fgt": "24.66%", "Model B Fgt": "21.71%", "Δ Fgt": "-2.95%"},
        {"Seed": "Mean ± Std", "Model A Acc": "62.64 ± 0.57%", "Model B Acc": "63.43 ± 1.60%", "Δ Acc": "+0.79 ± 2.12%", "Model A F1": "0.1987 ± 0.003", "Model B F1": "0.2389 ± 0.029", "Δ Macro-F1": "+0.0402 ± 0.032", "Model A Fgt": "24.04 ± 0.96%", "Model B Fgt": "23.76 ± 2.21%", "Δ Fgt": "-0.28 ± 3.28%"},
    ]
    st.dataframe(pd.DataFrame(seed_data_76), use_container_width=True, hide_index=True)

    stat_76 = results.get("evaluation_results", {}).get("without_destination_port", {}).get("statistical_tests", {})
    t_f1 = stat_76.get("paired_t_test_macro_f1", {})
    t_acc = stat_76.get("paired_t_test_accuracy", {})

    st.markdown(f"""
    - **Paired $t$-test on Global Accuracy:** $t(2) = {t_acc.get('t_statistic', 0):.4f}$, $p = {t_acc.get('p_value', 1):.4f}$ (Not statistically significant at $\\alpha = 0.05$)
    - **Paired $t$-test on Macro-F1:** $t(2) = {t_f1.get('t_statistic', 0):.4f}$, $p = {t_f1.get('p_value', 1):.4f}$ (Not statistically significant at $\\alpha = 0.05$ due to small sample size, despite positive gain on all 3 seeds)
    """)

    st.markdown("---")

    # Macro-F1 Definition Clarification
    st.subheader("📐 Rigorous Methodology: Distinction in Macro-F1 Formulations")
    st.markdown("""
    In literature, two distinct mathematical formulas are used to report Macro-F1 across random seeds:
    
    1. **Mean of Per-Seed Macro-F1 ($\\overline{\\text{Macro-F1}}$):**  
       $$\\overline{\\text{Macro-F1}} = \\frac{1}{K}\\sum_{k=1}^K \\text{Macro-F1}^{(k)}$$
       
    2. **Macro-F1 from the Averaged Confusion Matrix ($\\text{Macro-F1}(\\overline{C})$):**  
       $$\\text{Macro-F1}(\\overline{C}) = \\frac{1}{C}\\sum_{c=1}^C \\frac{2 \\cdot P_c(\\overline{C}) \\cdot R_c(\\overline{C})}{P_c(\\overline{C}) + R_c(\\overline{C})}$$

    Because the F1 score is a non-linear harmonic mean of ratios, by Jensen's inequality:
    $$\\overline{\\text{Macro-F1}} \\neq \\text{Macro-F1}(\\overline{C})$$
    """)

    f1_diff_table = [
        {"Setting": "Without Destination Port (76 feats)", "Model": "Model A (Naive)", "Mean Per-Seed F1": "0.1987 ± 0.0026", "Averaged CM F1": "0.1985", "Discrepancy": "-0.0002"},
        {"Setting": "Without Destination Port (76 feats)", "Model": "Model B (EWC)", "Mean Per-Seed F1": "0.2389 ± 0.0293", "Averaged CM F1": "0.2381", "Discrepancy": "-0.0008"},
        {"Setting": "With Destination Port (77 feats, Shared)", "Model": "Model A (Naive)", "Mean Per-Seed F1": "0.2479 ± 0.0166", "Averaged CM F1": "0.2386", "Discrepancy": "-0.0093"},
        {"Setting": "With Destination Port (77 feats, Shared)", "Model": "Model B (EWC)", "Mean Per-Seed F1": "0.2942 ± 0.0351", "Averaged CM F1": "0.2886", "Discrepancy": "-0.0056"},
    ]
    st.dataframe(pd.DataFrame(f1_diff_table), use_container_width=True, hide_index=True)

