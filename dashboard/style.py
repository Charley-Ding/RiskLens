"""Shared look for the dashboard: colors, one Plotly template, minimal CSS.

Status colors (APPROVE, DECLINE, WARN) are only for status, always next to a
text label. Charts use the primary blue and neutral grays.
"""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

TEXT = "#172033"
MUTED = "#5B6577"
PANEL = "#F3F5F8"
GRID = "#E6EAF0"
PRIMARY = "#0F4C81"
SECONDARY = "#8A94A6"
LIGHT = "#C3CAD6"
APPROVE = "#177E6B"
DECLINE = "#B83A4B"
WARN = "#B7791F"
FONT = "IBM Plex Sans, sans-serif"

pio.templates["risklens"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=13, color=TEXT),
    title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left", y=0.97, yanchor="top"),
    paper_bgcolor="white", plot_bgcolor="white",
    colorway=[PRIMARY, SECONDARY, "#5B8DB8", LIGHT],
    xaxis=dict(showgrid=False, linecolor=LIGHT, ticks="outside", tickcolor=LIGHT,
               automargin=True, title=dict(standoff=8, font=dict(size=12, color=MUTED))),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=LIGHT, automargin=True,
               title=dict(standoff=8, font=dict(size=12, color=MUTED))),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=8, r=16, t=56, b=8),
    hoverlabel=dict(font=dict(family=FONT, size=12)),
))
pio.templates.default = "risklens"

CSS = """
<style>
  .block-container {padding-top: 1.5rem; max-width: 1280px;}
  [data-testid="stMetricValue"], [data-testid="stDataFrame"], .rl-num {
    font-variant-numeric: tabular-nums;}
  .rl-muted {color: #5B6577; font-size: 0.9rem;}
  .rl-status {font-weight: 600; letter-spacing: 0.04em;}
</style>
"""


def apply():
    st.markdown(CSS, unsafe_allow_html=True)


def status_label(text: str, kind: str) -> str:
    """Colored status word. kind: approve | decline | warn."""
    color = {"approve": APPROVE, "decline": DECLINE, "warn": WARN}[kind]
    return f"<span class='rl-status' style='color:{color}'>{text}</span>"
