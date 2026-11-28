"""Cybersecurity Dark Theme and Styling Utilities for CL-IDS Research Dashboard."""

import streamlit as st

CYBER_CSS = """
<style>
/* Main app dark background and typography */
.stApp {
    background-color: #0d1117;
    color: #c9d1d9;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #58a6ff;
}

/* Top header and banners */
.cyber-header {
    background: linear-gradient(135deg, #161b22 0%, #0f141c 100%);
    border: 1px solid #30363d;
    border-left: 4px solid #58a6ff;
    padding: 20px 24px;
    border-radius: 8px;
    margin-bottom: 24px;
}
.cyber-header h1 {
    color: #ffffff;
    font-size: 26px;
    font-weight: 700;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}
.cyber-header p {
    color: #8b949e;
    font-size: 14px;
    margin: 0;
}

/* Metric Cards */
.cyber-card {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 16px;
    transition: all 0.2s ease-in-out;
}
.cyber-card:hover {
    border-color: #58a6ff;
    box-shadow: 0 4px 12px rgba(88, 166, 255, 0.1);
}
.cyber-card-title {
    color: #8b949e;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-weight: 600;
    margin-bottom: 6px;
}
.cyber-card-value {
    color: #ffffff;
    font-size: 26px;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    margin-bottom: 4px;
}
.cyber-card-subtitle {
    color: #8b949e;
    font-size: 12px;
}

/* Badges */
.cyber-badge {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 12px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.3px;
    margin-right: 6px;
}
.badge-blue { background-color: rgba(56, 139, 253, 0.15); color: #58a6ff; border: 1px solid rgba(56, 139, 253, 0.4); }
.badge-green { background-color: rgba(46, 160, 67, 0.15); color: #3fb950; border: 1px solid rgba(46, 160, 67, 0.4); }
.badge-red { background-color: rgba(248, 81, 73, 0.15); color: #f85149; border: 1px solid rgba(248, 81, 73, 0.4); }
.badge-amber { background-color: rgba(210, 153, 34, 0.15); color: #d29922; border: 1px solid rgba(210, 153, 34, 0.4); }
.badge-purple { background-color: rgba(188, 140, 255, 0.15); color: #bc8cff; border: 1px solid rgba(188, 140, 255, 0.4); }

/* Tables */
.dataframe {
    background-color: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #c9d1d9 !important;
}
.dataframe th {
    background-color: #21262d !important;
    color: #58a6ff !important;
    font-weight: 600 !important;
}

/* Alert boxes */
.cyber-alert-info {
    background-color: rgba(56, 139, 253, 0.1);
    border-left: 4px solid #58a6ff;
    padding: 12px 16px;
    border-radius: 4px;
    margin: 12px 0;
    font-size: 13px;
    color: #c9d1d9;
}
.cyber-alert-warning {
    background-color: rgba(210, 153, 34, 0.1);
    border-left: 4px solid #d29922;
    padding: 12px 16px;
    border-radius: 4px;
    margin: 12px 0;
    font-size: 13px;
    color: #c9d1d9;
}
.cyber-alert-danger {
    background-color: rgba(248, 81, 73, 0.1);
    border-left: 4px solid #f85149;
    padding: 12px 16px;
    border-radius: 4px;
    margin: 12px 0;
    font-size: 13px;
    color: #c9d1d9;
}
</style>
"""


def apply_custom_styling():
    """Applies cyber dark CSS styling to Streamlit application."""
    st.markdown(CYBER_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, badges: list = None):
    """Renders a standardized cybersecurity banner header."""
    badge_html = ""
    if badges:
        for text, btype in badges:
            cls_name = f"badge-{btype}"
            badge_html += f'<span class="cyber-badge {cls_name}">{text}</span>'

    header_html = f"""
    <div class="cyber-header">
        <h1>{title}</h1>
        <p>{subtitle}</p>
        <div style="margin-top: 10px;">{badge_html}</div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)


def render_metric_card(title: str, value: str, subtitle: str = "", delta: str = None, delta_color: str = "blue"):
    """Renders a styled dark metric card."""
    delta_html = ""
    if delta:
        d_cls = f"badge-{delta_color}"
        delta_html = f'<div style="margin-top: 6px;"><span class="cyber-badge {d_cls}">{delta}</span></div>'

    card_html = f"""
    <div class="cyber-card">
        <div class="cyber-card-title">{title}</div>
        <div class="cyber-card-value">{value}</div>
        <div class="cyber-card-subtitle">{subtitle}</div>
        {delta_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

