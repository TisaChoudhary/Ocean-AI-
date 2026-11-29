"""Custom CSS styling for AgentForge AI premium SaaS dashboard."""

from __future__ import annotations


def get_theme_css(dark_mode: bool = False) -> str:
    if dark_mode:
        bg_app = "#0B1020"
        bg_sidebar = "#10172A"
        bg_card = "#131A2E"
        bg_card_alt = "#19223C"
        border = "#283558"
        text_main = "#F1F5F9"
        text_muted = "#94A3B8"
        accent = "#4F8BF9"
    else:
        bg_app = "#EAF4FF"
        bg_sidebar = "#D8EAFF"
        bg_card = "#FFFFFF"
        bg_card_alt = "#F4F9FF"
        border = "#BFDBFE"
        text_main = "#0F172A"
        text_muted = "#475569"
        accent = "#2563EB"

    return f"""
    <style>
    .stApp,
    [data-testid="stAppViewContainer"] {{
        background-color: {bg_app};
        color: {text_main};
    }}
    [data-testid="stHeader"] {{
        background-color: {bg_app};
    }}
    [data-testid="stSidebar"] {{
        background-color: {bg_sidebar};
        border-right: 1px solid {border};
    }}
    [data-testid="stSidebar"] * {{
        color: {text_main};
    }}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }}
    .af-card {{
        background: {bg_card};
        border: 1px solid {border};
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        transition: border-color 0.2s ease;
    }}
    .af-card:hover {{
        border-color: {accent};
    }}
    .af-metric-label {{
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {text_muted};
        margin-bottom: 0.25rem;
    }}
    .af-metric-val {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {text_main};
        line-height: 1.15;
    }}
    .af-metric-sub {{
        font-size: 0.78rem;
        color: {text_muted};
        margin-top: 0.2rem;
    }}
    .af-badge {{
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid transparent;
    }}
    .af-badge-green {{
        background: rgba(16, 185, 129, 0.14);
        color: #059669;
        border-color: rgba(16, 185, 129, 0.35);
    }}
    .af-badge-amber {{
        background: rgba(245, 158, 11, 0.14);
        color: #D97706;
        border-color: rgba(245, 158, 11, 0.35);
    }}
    .af-badge-red {{
        background: rgba(239, 68, 68, 0.14);
        color: #DC2626;
        border-color: rgba(239, 68, 68, 0.35);
    }}
    .af-badge-blue {{
        background: rgba(37, 99, 235, 0.14);
        color: {accent};
        border-color: rgba(37, 99, 235, 0.35);
    }}
    .af-stepper {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        background: {bg_card_alt};
        border: 1px solid {border};
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 1.1rem;
    }}
    .af-step-item {{
        font-size: 0.78rem;
        padding: 0.22rem 0.6rem;
        border-radius: 6px;
        border: 1px solid {border};
        color: {text_muted};
    }}
    .af-step-done {{
        background: rgba(16, 185, 129, 0.15);
        color: #059669;
        border-color: rgba(16, 185, 129, 0.4);
        font-weight: 600;
    }}
    .af-step-active {{
        background: rgba(37, 99, 235, 0.16);
        color: {accent};
        border-color: {accent};
        font-weight: 700;
    }}
    </style>
    """
