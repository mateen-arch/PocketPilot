"""Accessible, theme-token data table renderer for read-only evidence."""
from __future__ import annotations
import html
import pandas as pd
import streamlit as st

def render_table(frame: pd.DataFrame, *, hide_index: bool = False, label: str = "Data table") -> None:
    shown=frame.reset_index(drop=True) if hide_index else frame
    table=shown.to_html(index=not hide_index,escape=True,border=0,classes="pp-data-table")
    st.markdown(f'<div class="pp-table-region" role="region" tabindex="0" aria-label="{html.escape(label,quote=True)}">{table}</div>',unsafe_allow_html=True)

def themed_caption(text: str) -> None:
    """Render escaped caption text with the current palette's readable muted token."""
    st.markdown(f'<p style="color:var(--muted)">{html.escape(str(text))}</p>',unsafe_allow_html=True)
