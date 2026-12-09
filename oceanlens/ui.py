"""Shared presentation helpers for the Streamlit dashboard."""
from pathlib import Path

import streamlit as st


_STYLE_PATH = Path(__file__).with_name("ui.css")


def apply_ui_styles() -> None:
    """Load the app's small, presentation-only stylesheet."""
    st.html(f"<style>{_STYLE_PATH.read_text(encoding='utf-8')}</style>")
