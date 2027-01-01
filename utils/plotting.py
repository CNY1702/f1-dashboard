"""Plotting & presentation helpers: broadcast-grade dark theme, consistent
chart rendering, shared figure builders, and auto-generated insight callouts."""

import pandas as pd
import plotly.graph_objects as go
import plotly.subplots as sp
import streamlit as st

from .data_loader import COMPOUND_COLORS
from .telemetry_math import fmt_lap_time

# --- THEME PALETTE ---
F1_CRIMSON = "#E10600"
TELEMETRY_CYAN = "#00D2BE"
OBSIDIAN_CARD = "#101418"
OBSIDIAN_BORDER = "#1E242B"
TEXT_PRIMARY = "#F2F4F6"
TEXT_MUTED = "#9AA3AB"

PLOTLY_CONFIG = {
    "responsive": True,
    "scrollZoom": False,
    "displayModeBar": False,
}

DARK_TEMPLATE = "plotly_dark"

# Page-level CSS: obsidian card surfaces, accent borders, mobile-first grids.
PAGE_CSS = f"""
<style>
    :root {{
        --f1-crimson: {F1_CRIMSON};
        --telemetry-cyan: {TELEMETRY_CYAN};
        --obsidian-card: {OBSIDIAN_CARD};
        --obsidian-border: {OBSIDIAN_BORDER};
    }}

    /* Global canvas: deep carbon background */
    .stApp {{
        background: linear-gradient(180deg, #0B0E11 0%, #101418 100%);
    }}
    .block-container {{ padding-top: 3.25rem; max-width: 1500px; }}

    /* Obsidian card surfaces for expanders, dataframes, metrics */
    div[data-testid="stExpander"], div[data-testid="stDataFrame"],
    div[data-testid="stMetric"] {{
        background: {OBSIDIAN_CARD};
        border: 1px solid {OBSIDIAN_BORDER};
        border-radius: 12px;
        padding: 6px 8px;
    }}

    /* Accent the metric value with telemetry cyan, label in muted gray */
    div[data-testid="stMetricValue"] {{ color: {TEXT_PRIMARY}; font-size: 1.35rem !important; }}
    div[data-testid="stMetricLabel"] {{ color: {TEXT_MUTED}; font-size: 0.85rem !important; }}
    div[data-testid="stMetric"] {{ border-top: 2px solid {TELEMETRY_CYAN}33; }}

    /* Tabs: wrap gracefully on phones, active tab carries crimson underline */
    button[data-baseweb="tab"] {{
        padding-left: 10px !important;
        padding-right: 10px !important;
        white-space: normal !important;
        font-size: 0.9rem !important;
        color: {TEXT_MUTED};
        border-bottom: 3px solid transparent;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: {TEXT_PRIMARY} !important;
        border-bottom: 3px solid {F1_CRIMSON} !important;
    }}

    /* Insight callout cards */
    .insight-card {{
        background: linear-gradient(135deg, {OBSIDIAN_CARD} 0%, #171E25 100%);
        border: 1px solid {OBSIDIAN_BORDER};
        border-left: 4px solid {TELEMETRY_CYAN};
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 6px;
    }}
    .insight-card .insight-title {{
        color: {TELEMETRY_CYAN};
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }}
    .insight-card .insight-body {{ color: {TEXT_PRIMARY}; font-size: 0.95rem; }}
    .insight-card .insight-body b, .insight-card .insight-body strong {{ color: {TEXT_PRIMARY}; }}
    .insight-card .team-badge {{
        display: inline-block;
        width: 10px; height: 10px;
        border-radius: 3px;
        margin-right: 6px;
        vertical-align: middle;
    }}
    .insight-card.crimson {{ border-left-color: {F1_CRIMSON}; }}
    .insight-card.crimson .insight-title {{ color: {F1_CRIMSON}; }}

    /* Race hero banner */
    .race-hero {{
        background: linear-gradient(100deg, #0B0E11 55%, rgba(225,6,0,0.18) 100%);
        border: 1px solid {OBSIDIAN_BORDER};
        border-left: 5px solid {F1_CRIMSON};
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }}
    .race-hero .hero-season {{
        color: {TELEMETRY_CYAN};
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }}
    .race-hero .hero-title {{
        color: {TEXT_PRIMARY};
        font-size: 2.1rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 2px 0 10px 0;
    }}
    .race-hero .hero-facts {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px 18px;
        color: {TEXT_MUTED};
        font-size: 0.92rem;
    }}
    .race-hero .hero-facts .fact b {{ color: {TEXT_PRIMARY}; }}
    .race-hero .winner-chip {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        background: rgba(255,255,255,0.05);
        border: 1px solid {OBSIDIAN_BORDER};
        border-radius: 999px;
        padding: 4px 12px;
        color: {TEXT_PRIMARY};
        font-size: 0.92rem;
    }}
    .race-hero .winner-chip .badge {{
        width: 12px; height: 12px;
        border-radius: 4px;
        display: inline-block;
    }}

    /* Teammate head-to-head stat cards */
    .h2h-card {{
        background: {OBSIDIAN_CARD};
        border: 1px solid {OBSIDIAN_BORDER};
        border-radius: 12px;
        padding: 12px 14px;
        text-align: center;
    }}
    .h2h-card .h2h-driver {{ color: {TEXT_MUTED}; font-size: 0.85rem; margin-bottom: 2px; }}
    .h2h-card .h2h-value {{ color: {TEXT_PRIMARY}; font-size: 1.5rem; font-weight: 700; }}
    .h2h-card .h2h-sub {{ color: {TEXT_MUTED}; font-size: 0.78rem; }}

    /* Mobile: 4-column KPI rows collapse to a 2x2 grid that never squishes */
    @media (max-width: 768px) {{
        .block-container {{
            padding-top: 3.25rem !important;
            padding-left: 0.8rem !important;
            padding-right: 0.8rem !important;
        }}
        div[data-testid="column"]:has(> div > div[data-testid="stMetric"]) {{
            flex: 1 1 45% !important;
            min-width: 45% !important;
        }}
        .race-hero .hero-title {{ font-size: 1.5rem; }}
        .race-hero {{ padding: 14px 16px; }}
    }}
</style>
"""


def inject_theme():
    """Apply the motorsport dark theme once per app run."""
    st.markdown(PAGE_CSS, unsafe_allow_html=True)


def render_chart(fig, **kwargs):
    """Single rendering entry point: applies the mobile-friendly config and
    container-width consistently to every chart in the app."""
    kwargs.setdefault("config", PLOTLY_CONFIG)
    kwargs.setdefault("width", "stretch")
    return st.plotly_chart(fig, **kwargs)


def apply_dark_theme(fig, height=None, showlegend=None):
    """Apply consistent dark chart chrome (backgrounds matched to cards)."""
    layout = {
        "template": DARK_TEMPLATE,
        "paper_bgcolor": OBSIDIAN_CARD,
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"color": TEXT_PRIMARY},
        "title": {"font": {"color": TEXT_PRIMARY}},
    }
    if height:
        layout["height"] = height
    if showlegend is not None:
        layout["showlegend"] = showlegend
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Hero banner
# ---------------------------------------------------------------------------

GP_FLAG_CODES = {
    "australian": "au", "australia": "au",
    "chinese": "cn", "china": "cn",
    "japanese": "jp", "japan": "jp",
    "bahrain": "bh",
    "saudi": "sa",
    "miami": "us", "united states": "us", "las vegas": "us",
    "canadian": "ca", "canada": "ca",
    "monaco": "mc",
    "barcelona": "es", "spanish": "es", "spain": "es", "madrid": "es",
    "austrian": "at", "austria": "at",
    "british": "gb", "great britain": "gb",
    "belgian": "be", "belgium": "be",
    "hungarian": "hu", "hungary": "hu",
    "dutch": "nl",
    "italian": "it", "italy": "it", "emilia": "it", "imola": "it",
    "azerbaijan": "az",
    "singapore": "sg",
    "mexico": "mx",
    "são paulo": "br", "sao paulo": "br", "brazil": "br",
    "qatar": "qa",
    "abu dhabi": "ae",
    "portuguese": "pt", "portugal": "pt", "portimao": "pt",
    "turkish": "tr", "türkiye": "tr", "turkiye": "tr", "turkey": "tr",
}


def _get_flag_url(grand_prix: str, year: int = None) -> str | None:
    gp_l = str(grand_prix).lower()
    if year == 2026 and "bahrain" in gp_l:
        return "https://flagcdn.com/w640/my.png"  # 2026 Bahrain GP at Sepang
    for key, code in GP_FLAG_CODES.items():
        if key in gp_l:
            return f"https://flagcdn.com/w640/{code}.png"
    return None


def _build_flag_overlay(grand_prix: str, year: int = None) -> str:
    flag_url = _get_flag_url(grand_prix, year)
    if not flag_url:
        return ""
    return (
        f'<div style="'
        f'position:absolute; top:0; right:0; bottom:0; width:46%; '
        f'background-image:url(\'{flag_url}\'); '
        f'background-size:75% auto; background-repeat:no-repeat; background-position:right center; '
        f'opacity:0.32; '
        f'-webkit-mask-image:linear-gradient(to left, rgba(0,0,0,1) 0%, rgba(0,0,0,0.65) 35%, rgba(0,0,0,0.15) 70%, rgba(0,0,0,0) 100%); '
        f'mask-image:linear-gradient(to left, rgba(0,0,0,1) 0%, rgba(0,0,0,0.65) 35%, rgba(0,0,0,0.15) 70%, rgba(0,0,0,0) 100%); '
        f'pointer-events:none; z-index:0;'
        f'"></div>'
    )


def render_race_hero(grand_prix, year, total_laps, winner_abbrev, winner_name,
                     winner_team, winner_team_color, fastest_abbrev,
                     fastest_time_str, fastest_compound):
    """Broadcast-style banner: GP, season, laps, winner chip, fastest lap."""
    color = winner_team_color or "#666666"
    winner_html = ""
    if winner_abbrev:
        winner_html = (
            f'<span class="winner-chip" style="display:inline-flex; align-items:center; gap:6px; margin:0;">'
            f'<span class="badge" style="background:{color}"></span>'
            f'🏆 Winner <b>{winner_abbrev}</b>'
            f'</span>'
        )
    fastest_html = ""
    if fastest_abbrev:
        fastest_html = (
            f'<span class="fact" style="display:inline-flex; align-items:center; gap:6px; margin:0;">'
            f'🟣 Fastest Lap <b>{fastest_abbrev} {fastest_time_str}</b>'
            + (f' on {fastest_compound}' if fastest_compound and str(fastest_compound) != "nan" else "")
            + '</span>'
        )
    flag_html = _build_flag_overlay(grand_prix, year)
    st.markdown(
        f"""
        <style>
            .race-hero::before, .race-hero::after {{
                display: none !important;
                content: none !important;
            }}
        </style>
        <div class="race-hero" style="position:relative; overflow:hidden; background:linear-gradient(90deg, #0E1117 0%, #151922 100%) !important;">
            {flag_html}
            <div style="position:relative; z-index:1;">
                <div class="hero-season">Formula 1 · {year} Season</div>
                <div class="hero-title">{grand_prix}</div>
                <div class="hero-facts" style="display:flex; align-items:center; flex-wrap:wrap; gap:14px;">
                    <span class="fact" style="display:inline-flex; align-items:center; gap:6px; margin:0;">🏁 <b>{total_laps}</b> laps</span>
                    {winner_html}
                    {fastest_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_quali_hero(grand_prix, year, pole_abbrev, pole_name, pole_team,
                      pole_team_color, pole_lap_str, q3_cutoff_str):
    """Broadcast-style qualifying banner: pole sitter chip, pole lap, cutoff."""
    color = pole_team_color or "#666666"
    pole_html = ""
    if pole_abbrev:
        pole_html = (
            f'<span class="winner-chip" style="display:inline-flex; align-items:center; gap:6px; margin:0;">'
            f'<span class="badge" style="background:{color}"></span>'
            f'👑 Pole Sitter <b>{pole_abbrev}</b>'
            + (f' <span style="color:{TEXT_MUTED}">· {pole_team}</span>' if pole_team else "")
            + '</span>'
        )
    pole_lap_html = ""
    if pole_lap_str:
        pole_lap_html = (
            f'<span class="fact" style="display:inline-flex; align-items:center; gap:6px; margin:0;">'
            f'⏱️ Pole Lap <b>{pole_abbrev} {pole_lap_str}</b></span>'
        )
    cutoff_html = ""
    if q3_cutoff_str:
        cutoff_html = (
            f'<span class="fact" style="display:inline-flex; align-items:center; gap:6px; margin:0;">'
            f'✂️ Q3 Cutoff <b>{q3_cutoff_str}</b></span>'
        )
    flag_html = _build_flag_overlay(grand_prix, year)
    st.markdown(
        f"""
        <style>
            .race-hero::before, .race-hero::after {{
                display: none !important;
                content: none !important;
            }}
        </style>
        <div class="race-hero quali-hero" style="position:relative; overflow:hidden; background:linear-gradient(90deg, #0E1117 0%, #151922 100%) !important;">
            {flag_html}
            <div style="position:relative; z-index:1;">
                <div class="hero-season">Formula 1 · {year} Season · Qualifying</div>
                <div class="hero-title">{grand_prix}</div>
                <div class="hero-facts" style="display:flex; align-items:center; flex-wrap:wrap; gap:14px;">
                    {pole_html}
                    {pole_lap_html}
                    {cutoff_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Insight callouts
# ---------------------------------------------------------------------------
def render_insight(label, body_html, accent="cyan"):
    """One insight card. `body_html` may contain <b> and team-badge spans."""
    cls = "insight-card crimson" if accent == "crimson" else "insight-card"
    st.markdown(
        f'<div class="{cls}"><div class="insight-title">{label}</div>'
        f'<div class="insight-body">{body_html}</div></div>',
        unsafe_allow_html=True,
    )


def team_badge_span(team_name):
    """Inline HTML chip carrying the official constructor color."""
    from .data_loader import get_team_color

    color = get_team_color(team_name)
    return f'<span class="team-badge" style="background:{color}"></span>'


def _fmt_q_gap(seconds):
    """Format a qualifying gap: sub-100ms in ms, else seconds with sign."""
    if seconds is None or pd.isna(seconds):
        return "N/A"
    if abs(seconds) < 0.1:
        return f"+{seconds * 1000:.0f}ms"
    return f"+{seconds:.3f}s"


def compute_insights(session, drivers):
    """Derive session-level insights for the callout cards.

    Returns (top_speed, top_gainer, best_compound) dicts; each None-safe.
      - top_speed: fastest speed-trap reading of the race (SpeedST/telemetry)
      - top_gainer: largest grid->finish position improvement (results)
      - best_compound: compound with the lowest degradation slope (laps ML-lite)
    """
    results = session.results
    top_speed = None
    top_gainer = None
    best_compound = None

    # --- Top speed trap: SpeedST column if present, else telemetry max ---
    laps = session.laps
    if "SpeedST" in laps.columns and laps["SpeedST"].notna().any():
        idx = laps["SpeedST"].idxmax()
        row = laps.loc[idx]
        team = None
        if results is not None and not results.empty and "Abbreviation" in results.columns:
            match = results[results["Abbreviation"] == row["Driver"]]
            if not match.empty:
                team = match.iloc[0].get("TeamName")
        top_speed = {
            "driver": row["Driver"],
            "team": team,
            "speed": float(row["SpeedST"]),
        }
    else:
        best = None
        for drv in drivers:
            _, tel = None, None
            try:
                tel = session.get_driver_telemetry(drv)
            except Exception:
                tel = None
            if tel is None or tel.empty or "Speed" not in tel.columns:
                continue
            m = tel["Speed"].max()
            if best is None or m > best[0]:
                best = (m, drv)
        if best:
            team = None
            if results is not None and not results.empty and "Abbreviation" in results.columns:
                match = results[results["Abbreviation"] == best[1]]
                if not match.empty:
                    team = match.iloc[0].get("TeamName")
            top_speed = {"driver": best[1], "team": team, "speed": float(best[0])}

    # --- Biggest position gainer: grid -> finish ---
    if results is not None and not results.empty and {"GridPosition", "Position", "Abbreviation", "TeamName"}.issubset(results.columns):
        res = results.dropna(subset=["GridPosition", "Position"]).copy()
        if not res.empty:
            res["gain"] = res["GridPosition"] - res["Position"]  # positive = gained
            g = res.loc[res["gain"].idxmax()]
            if g["gain"] > 0:
                top_gainer = {
                    "driver": g["Abbreviation"],
                    "team": g["TeamName"],
                    "gain": int(g["gain"]),
                    "grid": int(g["GridPosition"]),
                    "finish": int(g["Position"]),
                }

    # --- Lowest degradation compound: OLS slope of lap time vs tyre life ---
    if "Compound" in laps.columns and {"TyreLife", "LapTime"}.issubset(laps.columns):
        slopes = {}
        for compound, grp in laps.dropna(subset=["TyreLife", "LapTime"]).groupby("Compound"):
            c = str(compound).upper()
            if c not in COMPOUND_COLORS:  # skip UNKNOWN etc.
                continue
            if pd.api.types.is_timedelta64_dtype(grp["LapTime"]):
                sec = grp["LapTime"].dt.total_seconds()
            else:
                sec = pd.to_numeric(grp["LapTime"], errors="coerce")
            x = grp["TyreLife"].astype(float)
            if len(grp) < 8 or x.nunique() < 3:
                continue
            slope = float(np_cov_slope(x, sec))
            slopes[c] = slope
        if slopes:
            best_c = min(slopes, key=slopes.get)
            best_compound = {"compound": best_c, "slope": slopes[best_c], "color": COMPOUND_COLORS[best_c]}

    return top_speed, top_gainer, best_compound


def np_cov_slope(x, y):
    """OLS slope without sklearn: cov(x, y) / var(x)."""
    import numpy as np

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or x.var() == 0:
        return 0.0
    return float(np.cov(x, y)[0, 1] / x.var())


def render_insight_row(top_speed, top_gainer, best_compound):
    """Render the three auto-generated insight cards in a horizontal 3-column
    row (compact on desktop; graceful when some insights are unavailable)."""
    cards = []
    if top_speed:
        badge = team_badge_span(top_speed.get("team"))
        team_name = top_speed.get("team") or ""
        cards.append((
            "⚡ Top Speed Trap",
            f'{badge}<b>{top_speed["driver"]}</b> hit <b>{top_speed["speed"]:.0f} km/h</b>'
            + (f' <span style="color:{TEXT_MUTED}">· {team_name}</span>' if team_name else ""),
            "cyan",
        ))
    if top_gainer:
        badge = team_badge_span(top_gainer.get("team"))
        team_name = top_gainer.get("team") or ""
        cards.append((
            "📈 Biggest Position Gainer",
            f'{badge}<b>{top_gainer["driver"]}</b> climbed <b>P{top_gainer["grid"]} → P{top_gainer["finish"]}</b>'
            f' (+{top_gainer["gain"]} places)'
            + (f' <span style="color:{TEXT_MUTED}">· {team_name}</span>' if team_name else ""),
            "crimson",
        ))
    if best_compound:
        cards.append((
            "🛞 Lowest Tire Degradation",
            f'<span class="team-badge" style="background:{best_compound["color"]}"></span>'
            f'<b>{best_compound["compound"].title()}</b> held pace best '
            f'(<b>{best_compound["slope"]:+.3f}s/lap</b> average wear slope across the grid)',
            "cyan",
        ))

    if not cards:
        return
    cols = st.columns(len(cards))
    for col, (label, body, accent) in zip(cols, cards):
        with col:
            render_insight(label, body, accent=accent)


# ---------------------------------------------------------------------------
# Qualifying insights
# ---------------------------------------------------------------------------

def compute_quali_insights(session):
    """Derive the three qualifying takeaway cards from a Q session.

    Returns (pole_lap, p2_margin, top_speed) dicts; each None-safe.
      - pole_lap: fastest overall qualifying lap (pole, unless shootout order
        differs from time order)
      - p2_margin: closest gap to pole among the other qualifiers
      - top_speed: fastest speed-trap reading (SpeedST, else telemetry max)
    """
    laps = session.laps
    pole_lap = None
    p2_margin = None
    top_speed = None

    if laps is not None and not laps.empty and "LapTime" in laps.columns:
        valid = laps.dropna(subset=["LapTime"])
        if not valid.empty:
            pole_row = valid.loc[valid["LapTime"].idxmin()]
            pole_sec = pole_row["LapTime"].total_seconds()
            rest = valid[valid["Driver"] != pole_row["Driver"]]
            if not rest.empty:
                p2_row = rest.loc[rest["LapTime"].idxmin()]
                p2_margin = {
                    "driver": p2_row["Driver"],
                    "gap": p2_row["LapTime"].total_seconds() - pole_sec,
                }
            pole_lap = {
                "driver": pole_row["Driver"],
                "seconds": pole_sec,
            }

    # Top speed trap: SpeedST column if present, else telemetry max
    if laps is not None and not laps.empty and "SpeedST" in laps.columns and laps["SpeedST"].notna().any():
        idx = laps["SpeedST"].idxmax()
        row = laps.loc[idx]
        top_speed = {"driver": row["Driver"], "speed": float(row["SpeedST"])}
    else:
        best = None
        for drv in sorted(pd.unique(laps["Driver"]) if laps is not None and not laps.empty else []):
            try:
                tel = session.get_driver_telemetry(drv)
            except Exception:
                tel = None
            if tel is None or tel.empty or "Speed" not in tel.columns:
                continue
            m = tel["Speed"].max()
            if best is None or m > best[0]:
                best = (m, drv)
        if best:
            top_speed = {"driver": best[1], "speed": float(best[0])}

    return pole_lap, p2_margin, top_speed


def render_quali_insight_row(pole_lap, p2_margin, top_speed):
    """Render the three qualifying takeaway cards in a horizontal 3-column row
    (compact on desktop; graceful when some insights are unavailable)."""
    cards = []
    if pole_lap:
        cards.append((
            "⏱️ Pole Lap",
            f'<b>{pole_lap["driver"]}</b> · <b>{fmt_lap_time(pole_lap["seconds"])}</b>',
            "cyan",
        ))
    if p2_margin:
        cards.append((
            "🎯 Closest Gap to Pole",
            f'<b>{p2_margin["driver"]}</b> missed pole by <b>{_fmt_q_gap(p2_margin["gap"])}</b>',
            "crimson",
        ))
    if top_speed:
        cards.append((
            "⚡ Quali Top Speed Trap",
            f'<b>{top_speed["driver"]}</b> hit <b>{top_speed["speed"]:.0f} km/h</b>',
            "cyan",
        ))

    if not cards:
        return
    cols = st.columns(len(cards))
    for col, (label, body, accent) in zip(cols, cards):
        with col:
            render_insight(label, body, accent=accent)


# ---------------------------------------------------------------------------
# Teammate head-to-head stat cards
# ---------------------------------------------------------------------------

def render_h2h_cards(d1, d2, stats_d1, stats_d2, team_color):
    """Paired head-to-head stat cards (qualifying/race/points summary)."""
    color = team_color or "#666666"
    cards = []
    for drv, s in ((d1, stats_d1), (d2, stats_d2)):
        cards.append(f"""
        <div class="h2h-card">
            <div class="h2h-driver"><b>{drv}</b></div>
            <div class="h2h-value">P{s["finish"]}</div>
            <div class="h2h-sub">Finished (Grid P{s["grid"]}) · {s["points"]:.0f} pts</div>
            <div class="h2h-sub">Fastest lap {s["fastest"]}</div>
            <div class="h2h-sub">Avg race pace {s["avg_pace"]}</div>
        </div>
        """)
    st.markdown(
        f'<div style="display:grid;grid-template-columns:1fr auto 1fr;gap:10px;align-items:center;">'
        f'<div>{cards[0]}</div>'
        f'<div style="color:{TEXT_MUTED};font-weight:800;font-size:1.1rem;">VS</div>'
        f'<div>{cards[1]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Shared figure builders
# ---------------------------------------------------------------------------

def style_track_map(fig, height=700, marker_size=4):
    """Shared layout for GPS track-map scatter plots (square axes, no axes)."""
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_traces(marker=dict(size=marker_size))
    fig.update_layout(
        template=DARK_TEMPLATE,
        paper_bgcolor=OBSIDIAN_CARD,
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
        height=height,
        font={"color": TEXT_PRIMARY},
    )
    return fig


def normalize_brake_series(brake_series):
    """Brake channel as plottable numeric: bool -> 0/1 ints, else pass-through."""
    if brake_series is None:
        return None
    if brake_series.dtype == bool:
        return brake_series.astype(int)
    return brake_series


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

    solo_colors = {"Throttle": TELEMETRY_CYAN, "Brake": F1_CRIMSON, "Gear": "#FFF200"}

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
        paper_bgcolor=OBSIDIAN_CARD,
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_PRIMARY},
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


def driver_line_colors(session, drivers_list, fallback_palette=None):
    """Official constructor color per driver, for consistent multi-driver charts.

    Teammates sharing a team get alternating lightness so traces stay distinct.
    """
    from .data_loader import get_team_color

    palette = fallback_palette or ["#66B2FF", "#FFFFFF", "#FFD166", "#C77DFF"]
    team_seen = {}
    colors = {}
    for drv in drivers_list:
        team = None
        results = session.results
        if results is not None and not results.empty and "Abbreviation" in results.columns:
            match = results[results["Abbreviation"] == drv]
            if not match.empty:
                team = match.iloc[0].get("TeamName")
        color = get_team_color(team)
        n = team_seen.get(team, 0)
        team_seen[team] = n + 1
        if n > 0:
            color = palette[(n - 1) % len(palette)]
        colors[drv] = color
    return colors
