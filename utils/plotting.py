"""Plotting helpers: consistent chart rendering config and the shared figure
builders for the telemetry subplot stack and track-map scatter layouts."""

import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as sp
import streamlit as st

from .data_loader import COMPOUND_COLORS

PLOTLY_CONFIG = {
    "responsive": True,
    "scrollZoom": False,
    "displayModeBar": False,
}

DARK_TEMPLATE = "plotly_dark"


def render_chart(fig, **kwargs):
    """Single rendering entry point: applies the mobile-friendly config and
    container-width consistently to every chart in the app."""
    kwargs.setdefault("config", PLOTLY_CONFIG)
    kwargs.setdefault("width", "stretch")
    return st.plotly_chart(fig, **kwargs)


def style_track_map(fig, height=700, marker_size=4):
    """Shared layout for GPS track-map scatter plots (square axes, no axes)."""
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_traces(marker=dict(size=marker_size))
    fig.update_layout(
        template=DARK_TEMPLATE,
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
        height=height,
    )
    return fig


def normalize_brake_series(brake_series):
    """Brake channel as plottable numeric: bool -> 0/1 ints, else pass-through."""
    if brake_series is None:
        return None
    if brake_series.dtype == bool:
        return brake_series.astype(int)
    return brake_series


# ---------------------------------------------------------------------------
# Telemetry subplot stack (speed / throttle / brake / gear [, delta])
# ---------------------------------------------------------------------------

def build_telemetry_figure(
    tel_1,
    tel_2=None,
    driver_1="",
    driver_2="",
    color_1="#FF1801",
    color_2="#00D2BE",
    lap_desc_1="",
    lap_desc_2="",
    delta_time=None,
    delta_dist=None,
    height=720,
):
    """Build the shared speed/throttle/brake/gear (+ optional delta) stack.

    tel_2=None renders the solo 4-row layout; passing tel_2 renders the
    comparison layout with 5 rows including the delta trace.
    """
    compare = tel_2 is not None and not tel_2.empty
    rows = 5 if compare else 4

    if compare:
        subplot_titles = (
            f"Speed Comparison: {driver_1} vs {driver_2}",
            "Throttle (%)",
            "Brake Application",
            "Gear Selection",
            f"Time Delta (Negative = {driver_1} ahead | Positive = {driver_2} ahead)",
        )
        row_heights = [0.35, 0.18, 0.12, 0.15, 0.20]
    else:
        subplot_titles = (
            f"Speed Trace: {driver_1} ({lap_desc_1})",
            "Throttle (%)",
            "Brake Application",
            "Gear Selection",
        )
        row_heights = [0.45, 0.20, 0.15, 0.20]

    fig = sp.make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03 if compare else 0.04,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    solo_colors = {"Throttle": "#00D2BE", "Brake": "#FF3333", "Gear": "#FFF200"}

    def add_pair(row, y1, y2, name_1, name_2, color_a, color_b, shape=None, fill=None, scattergl=True):
        scatter_cls = go.Scattergl if scattergl else go.Scatter
        line_a = dict(color=color_a, width=2 if row == 1 else 1.5)
        line_b = dict(color=color_b, width=2 if row == 1 else 1.5)
        if shape:
            line_a["shape"] = shape
            line_b["shape"] = shape
        trace_a = scatter_cls(
            x=tel_1["Distance"], y=y1, name=name_1, line=line_a,
            fill=fill if not compare else None, showlegend=not compare or row == 1,
        )
        fig.add_trace(trace_a, row=row, col=1)
        if compare:
            trace_b = scatter_cls(
                x=tel_2["Distance"], y=y2, name=name_2, line=line_b,
                fill=fill, showlegend=row == 1,
            )
            fig.add_trace(trace_b, row=row, col=1)
        elif fill:
            # Solo view: fill the single trace
            fig.data[-1].fill = fill

    b1 = normalize_brake_series(tel_1["Brake"]) if "Brake" in tel_1.columns else None
    b2 = normalize_brake_series(tel_2["Brake"]) if compare and "Brake" in tel_2.columns else None

    add_pair(1, tel_1["Speed"], tel_2["Speed"] if compare else None,
             f"{driver_1} {lap_desc_1}".strip(),
             f"{driver_2} {lap_desc_2}".strip(), color_1, color_2)

    add_pair(2, tel_1["Throttle"], tel_2["Throttle"] if compare else None,
             f"{driver_1} Throttle" if compare else "Throttle",
             f"{driver_2} Throttle", color_1 if compare else solo_colors["Throttle"],
             color_2 if compare else solo_colors["Throttle"])

    brake_fill = "tozeroy"
    if b1 is not None:
        add_pair(3, b1, b2,
                 f"{driver_1} Brake" if compare else "Brake",
                 f"{driver_2} Brake",
                 color_1 if compare else solo_colors["Brake"],
                 color_2 if compare else solo_colors["Brake"],
                 fill=brake_fill)

    add_pair(4, tel_1["nGear"], tel_2["nGear"] if compare else None,
             f"{driver_1} Gear" if compare else "Gear",
             f"{driver_2} Gear",
             color_1 if compare else solo_colors["Gear"],
             color_2 if compare else solo_colors["Gear"],
             shape="hv", scattergl=False)

    if compare and delta_time is not None and delta_dist is not None:
        fig.add_trace(
            go.Scattergl(
                x=delta_dist, y=delta_time, name="Delta-T",
                line=dict(color="#FFFFFF", width=1.5), fill="tozeroy", showlegend=False,
            ),
            row=5, col=1,
        )

    fig.update_yaxes(title_text="km/h", row=1, col=1)
    fig.update_yaxes(title_text="Throttle %", range=[-5, 105], row=2, col=1)
    if b1 is not None:
        brake_range = [-0.1, 1.1] if (b1.max() <= 1) else [-5, 105]
        fig.update_yaxes(title_text="Brake", range=brake_range, row=3, col=1)
    fig.update_yaxes(title_text="Gear", dtick=1, range=[0.5, 8.5], row=4, col=1)
    if compare:
        fig.update_yaxes(title_text="Delta (s)", row=5, col=1)

    fig.update_xaxes(title_text="Track Distance (m)", row=rows, col=1)
    fig.update_layout(
        template=DARK_TEMPLATE, height=height, hovermode="x unified",
        showlegend=compare,
    )
    return fig


def compound_color_map():
    """Shared tire-compound color palette."""
    return dict(COMPOUND_COLORS)


def compound_color_for(compound, default="#888888"):
    """Color for a single compound label, case-insensitive with fallback."""
    if compound is None or (isinstance(compound, float) and pd.isna(compound)):
        return default
    return COMPOUND_COLORS.get(str(compound).upper(), default)
