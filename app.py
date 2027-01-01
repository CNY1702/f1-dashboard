import os
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

import fastf1

from utils.data_loader import (
    SHOWCASE_DIR,
    get_available_gps,
    get_driver_color,
    get_standings_after_race,
    get_team_color,
    load_session,
)
from utils.plotting import (
    compound_color_map,
    compute_insights,
    compute_quali_insights,
    driver_line_colors,
    inject_theme,
    render_chart,
    render_h2h_cards,
    render_insight_row,
    render_quali_hero,
    render_quali_insight_row,
    render_race_hero,
    style_track_map,
    build_telemetry_figure,
    F1_CRIMSON,
    TELEMETRY_CYAN,
)
from utils.telemetry_math import (
    compute_delta_time,
    detect_corners,
    fmt_lap_time,
    get_telemetry_for_driver,
    lap_time_seconds,
    lap_time_str,
    match_corners_for_comparison,
)

# --- FASTF1 CACHE SETUP ---
cache_dir = os.path.join(tempfile.gettempdir(), "f1_cache")
os.makedirs(cache_dir, exist_ok=True)
try:
    fastf1.Cache.enable_cache(cache_dir)
except Exception:
    pass

# --- STREAMLIT PAGE CONFIG ---
st.set_page_config(page_title="F1 Telemetry Dashboard", layout="wide")

# Motorsport dark theme: obsidian cards, F1 crimson/cyan accents, mobile grid
inject_theme()

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Session Settings")

current_year = datetime.now().year

year = st.sidebar.number_input(
    "Year",
    min_value=2026,
    max_value=current_year,
    value=current_year,
    step=1,
)

st.sidebar.caption("⚠️ *Full telemetry and GPS data are only available from 2026 onward.*")

available_gps, default_gp_idx = get_available_gps(year)

grand_prix = st.sidebar.selectbox(
    "Grand Prix",
    available_gps,
    index=default_gp_idx,
)

session_type_label = st.sidebar.radio(
    "Session Type",
    ["Race", "Qualifying"],
    horizontal=True,
    help="Race mode shows the full race telemetry dashboard; "
         "Qualifying mode shows pole, Q1/Q2/Q3 classification and hot-lap battles.",
)
session_type = "R" if session_type_label == "Race" else "Q"

with st.spinner("Fetching F1 session data..."):
    session, load_error = load_session(year, grand_prix, session_type=session_type)

has_laps = False
if session is not None and load_error is None:
    try:
        if session.laps is not None and not session.laps.empty:
            has_laps = True
    except Exception:
        has_laps = False

if not has_laps:
    if session_type == "Q":
        st.error(f"⚠️ No Qualifying data available for the **{year} {grand_prix}**.")
        st.info(
            "This Grand Prix's Qualifying hasn't been exported to the offline dataset yet "
            "(run `python export_2026_showcase.py --session quali`), and no live "
            "qualifying session could be loaded. Switch back to **Race** mode to keep "
            "exploring this race."
        )
    else:
        st.error(f"⚠️ No session data available for the **{year} {grand_prix}**.")
        st.info(
            "This race either hasn't taken place yet or official timing data has not been published by Formula 1. "
            "Please select a past Grand Prix from the sidebar."
        )
    st.stop()

drivers = sorted(session.laps["Driver"].dropna().unique().tolist())

# ===========================================================================
# QUALIFYING MODE: dedicated hero, takeaways, and 3 quali tabs. Race mode
# below remains untouched.
# ===========================================================================
if session_type == "Q":
    results_df = session.results

    pole_abbrev = pole_name = pole_team = pole_team_color = None
    pole_lap_str = q3_cutoff_str = None
    if results_df is not None and not results_df.empty and "Position" in results_df.columns:
        pole_row = results_df[results_df["Position"] == 1]
        if not pole_row.empty:
            p = pole_row.iloc[0]
            pole_abbrev = p.get("Abbreviation")
            pole_name = p.get("FullName", pole_abbrev)
            pole_team = p.get("TeamName")
            pole_team_color = p.get("TeamColor")
            if pole_team_color and not str(pole_team_color).startswith("#"):
                pole_team_color = f"#{pole_team_color}"
            if not pole_team_color:
                pole_team_color = get_team_color(pole_team)

    # Pole lap: pole sitter's fastest qualifying lap (falls back to session best)
    try:
        session_fastest_q = session.laps.pick_fastest()
    except Exception:
        session_fastest_q = None
    if session_fastest_q is not None and pd.notna(session_fastest_q.get("LapTime")):
        pole_lap_str = lap_time_str(session_fastest_q)

    # Q3 cutoff: fastest lap time that did NOT make the top 10 shootout
    if results_df is not None and not results_df.empty and "Position" in results_df.columns:
        outside_top10 = results_df[pd.to_numeric(results_df["Position"], errors="coerce") > 10]
        if not outside_top10.empty and "Q2" in results_df.columns:
            q2_times = pd.to_timedelta(outside_top10["Q2"], errors="coerce").dropna()
            if not q2_times.empty:
                q3_cutoff_str = fmt_lap_time(q2_times.min().total_seconds())

    render_quali_hero(
        grand_prix, year,
        pole_abbrev, pole_name, pole_team, pole_team_color,
        pole_lap_str, q3_cutoff_str,
    )

    pole_i, p2_i, top_speed_i = compute_quali_insights(session)
    if pole_i or p2_i or top_speed_i:
        st.markdown("#### 🎯 Qualifying Key Takeaways")
        render_quali_insight_row(pole_i, p2_i, top_speed_i)

    q_tab_class, q_tab_tel, q_tab_battle = st.tabs([
        "📋 Q1/Q2/Q3 Classification", "📈 Hot-Lap Telemetry & Delta", "👥 Teammate Quali Battle"
    ])

    # ------------------------------------------------------------------
    # QUALI TAB 1: Q1/Q2/Q3 classification table
    # ------------------------------------------------------------------
    with q_tab_class:
        st.subheader(f"Qualifying Classification - {grand_prix} ({year})")

        if results_df is None or results_df.empty:
            st.info("No qualifying classification available for this session.")
        else:
            res = results_df.copy()

            def _q_str(val):
                ts = pd.to_timedelta(val, errors="coerce")
                if pd.isna(ts):
                    return ""
                return fmt_lap_time(ts.total_seconds())

            # Q1/Q2/Q3 columns are optional in the results frame (missing when
            # the dataset predates quali support); guard every read.
            q_cols = {"Q1", "Q2", "Q3"}.intersection(res.columns)

            def _min_q(col):
                if col not in res.columns:
                    return pd.NaT
                return pd.to_timedelta(res[col], errors="coerce").min()

            pole_time = _min_q("Q3")
            if pd.isna(pole_time):
                pole_time = _min_q("Q2")
            if pd.isna(pole_time):
                pole_time = _min_q("Q1")

            # Final time = best of Q1/Q2/Q3; gap computed against the pole time
            def _best_q(row):
                vals = pd.to_timedelta(
                    [row.get("Q3"), row.get("Q2"), row.get("Q1")], errors="coerce"
                )
                vals = vals.dropna()
                return vals.min() if not vals.empty else pd.NaT

            res["_best"] = res.apply(_best_q, axis=1)
            res = res.sort_values("Position")

            # Elimination zone indicators: bottom 5 of Q1, bottom 5 of Q2
            q1_elim, q2_elim, q3_cutoff_pos = set(), set(), 10
            if "Position" in res.columns:
                positions = pd.to_numeric(res["Position"], errors="coerce")
                q1_elim = set(res.loc[positions > 15, "Abbreviation"].dropna().tolist())
                q2_elim = set(res.loc[(positions > 10) & (positions <= 15), "Abbreviation"].dropna().tolist())

            rows = []
            for _, r in res.iterrows():
                pos = r.get("Position")
                try:
                    pos_int = int(pos)
                except (TypeError, ValueError):
                    pos_int = 99
                abbrev = r.get("Abbreviation", "")
                gap = ""
                best = r.get("_best")
                if pd.notna(best) and pd.notna(pole_time) and best > pole_time:
                    gap = f"+{(best - pole_time).total_seconds():.3f}s"
                elif pd.notna(best) and pd.notna(pole_time):
                    gap = "POLE"
                zone = ""
                if abbrev in q1_elim:
                    zone = "❌ Eliminated in Q1"
                elif abbrev in q2_elim:
                    zone = "❌ Eliminated in Q2"
                elif pos_int <= q3_cutoff_pos:
                    zone = "✅ Through to Q3"
                rows.append({
                    "Pos": pos_int,
                    "Driver": abbrev,
                    "Name": r.get("FullName", abbrev),
                    "Team": r.get("TeamName", ""),
                    "Q1": _q_str(r.get("Q1")),
                    "Q2": _q_str(r.get("Q2")),
                    "Q3": _q_str(r.get("Q3")),
                    "Gap to Pole": gap,
                    "Zone": zone,
                })

            class_df = pd.DataFrame(rows)
            st.dataframe(class_df, width="stretch", hide_index=True, height=650)
            st.caption(
                "❌ Q1: bottom 5 eliminated · ❌ Q2: next 5 eliminated · "
                "✅ Q3: top-10 shootout. Gap to pole is each driver's best "
                "qualifying time vs the pole lap."
            )

    # ------------------------------------------------------------------
    # QUALI TAB 2: hot-lap telemetry + delta for two drivers
    # ------------------------------------------------------------------
    with q_tab_tel:
        st.subheader("Hot-Lap Telemetry & Delta")

        c1_d, c2_d = st.columns(2)
        default_d1 = drivers[0]
        default_d2 = drivers[1] if len(drivers) > 1 else drivers[0]
        with c1_d:
            q_driver_1 = st.selectbox("Driver 1", drivers,
                                      index=drivers.index(default_d1), key="quali_tel_d1")
        with c2_d:
            q_driver_2 = st.selectbox("Driver 2", drivers,
                                      index=drivers.index(default_d2), key="quali_tel_d2")

        lap_1, tel_1 = get_telemetry_for_driver(session, q_driver_1)
        lap_2, tel_2 = get_telemetry_for_driver(session, q_driver_2)

        if q_driver_1 == q_driver_2:
            tel_2, lap_2 = None, None

        if tel_1 is None or tel_1.empty:
            st.warning(f"No qualifying telemetry found for {q_driver_1}.")
        else:
            lap_desc_1 = f"Fastest Quali Lap ({lap_time_str(lap_1)})" if lap_time_str(lap_1) else "Fastest Quali Lap"
            c1 = get_driver_color(session, q_driver_1, fallback="#FF1801")

            if tel_2 is not None and not tel_2.empty:
                lap_desc_2 = f"Fastest Quali Lap ({lap_time_str(lap_2)})" if lap_time_str(lap_2) else "Fastest Quali Lap"
                c2 = get_driver_color(session, q_driver_2, fallback="#00D2BE")
                if c1 == c2:
                    c2 = "#FFFFFF"

                delta_time, delta_dist = compute_delta_time(tel_1, tel_2, (q_driver_1, q_driver_2))
                fig_q_tel = build_telemetry_figure(
                    tel_1, tel_2,
                    driver_1=q_driver_1, driver_2=q_driver_2,
                    color_1=c1, color_2=c2,
                    lap_desc_1=lap_desc_1, lap_desc_2=lap_desc_2,
                    delta_time=delta_time, delta_dist=delta_dist,
                )
                render_chart(fig_q_tel)

                if lap_time_str(lap_1) and lap_time_str(lap_2):
                    t1s = lap_time_seconds(lap_1)
                    t2s = lap_time_seconds(lap_2)
                    if t1s is not None and t2s is not None:
                        faster, slower = (q_driver_1, q_driver_2) if t1s <= t2s else (q_driver_2, q_driver_1)
                        st.info(
                            f"⏱️ **{faster}**'s hot lap was **{abs(t1s - t2s):.3f}s** quicker "
                            f"than **{slower}**'s across the lap."
                        )
            else:
                if q_driver_1 != q_driver_2:
                    st.warning(f"No qualifying telemetry found for {q_driver_2}; showing {q_driver_1} only.")
                fig_q_single = build_telemetry_figure(
                    tel_1,
                    driver_1=q_driver_1,
                    color_1=c1,
                    lap_desc_1=lap_time_str(lap_1) if lap_1 is not None else "Fastest Quali Lap",
                )
                render_chart(fig_q_single)

    # ------------------------------------------------------------------
    # QUALI TAB 3: teammate qualifying battle
    # ------------------------------------------------------------------
    with q_tab_battle:
        st.subheader("⚔️ Teammate Qualifying Battle")

        if results_df is None or results_df.empty or not {"TeamName", "Abbreviation"}.issubset(results_df.columns):
            st.info("No paired teammate data available for this session.")
        else:
            laps_q = session.laps

            def _q_best(drv):
                try:
                    drv_laps = laps_q.pick_driver(drv)
                except Exception:
                    return None
                if drv_laps is None or drv_laps.empty:
                    return None
                valid = drv_laps.dropna(subset=["LapTime"])
                if valid.empty:
                    return None
                return valid["LapTime"].min().total_seconds()

            team_counts = results_df.groupby("TeamName")["Abbreviation"].nunique()
            valid_teams = team_counts[team_counts >= 2].index.tolist()

            if not valid_teams:
                st.info("No paired teammate data available for this session.")
            else:
                battle_rows = []
                for team in sorted(valid_teams):
                    teammates = results_df[results_df["TeamName"] == team]["Abbreviation"].tolist()[:2]
                    if len(teammates) < 2:
                        continue
                    d1, d2 = teammates
                    t1 = _q_best(d1)
                    t2 = _q_best(d2)
                    if t1 is None or t2 is None:
                        continue
                    faster, slower = (d1, d2) if t1 <= t2 else (d2, d1)
                    gap = abs(t1 - t2)
                    battle_rows.append({
                        "Team": team,
                        "Faster": faster,
                        "Slower": slower,
                        "Gap": gap,
                        "GapLabel": f"{gap * 1000:.0f}ms" if gap < 0.1 else f"{gap:.3f}s",
                    })

                if not battle_rows:
                    st.info("Not enough qualifying times to compare teammates.")
                else:
                    battle_df = pd.DataFrame(battle_rows)
                    battle_df["Label"] = battle_df["Faster"] + " ahead of " + battle_df["Slower"]

                    fig_battle = go.Figure()
                    for _, r in battle_df.iterrows():
                        fig_battle.add_trace(go.Bar(
                            y=[r["Label"]],
                            x=[r["Gap"]],
                            orientation="h",
                            name=r["Team"],
                            marker=dict(color=get_team_color(r["Team"], fallback="#FF5733")),
                            text=[r["GapLabel"]],
                            textposition="outside",
                            hovertext=f"{r['Team']}: {r['Faster']} vs {r['Slower']} — gap {r['GapLabel']}",
                            showlegend=False,
                        ))
                    fig_battle.update_layout(
                        title="Teammate Qualifying Gap (smaller bar = closer battle)",
                        xaxis_title="Qualifying Gap (seconds)",
                        template="plotly_dark",
                        height=max(420, len(battle_df) * 45),
                        paper_bgcolor="#101418",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "#F2F4F6"},
                    )
                    fig_battle.update_yaxes(autorange="reversed")
                    render_chart(fig_battle)

                    st.caption(
                        "Each bar shows how far the slower teammate's best qualifying "
                        "lap was behind the faster one. Bars are colored by constructor."
                    )

    st.stop()  # Qualifying view ends here; Race mode continues below.

# --- RACE HERO BANNER ---
results_df = session.results
winner_abbrev = winner_name = winner_team = winner_team_color = None
if results_df is not None and not results_df.empty and "Position" in results_df.columns:
    winner_row_res = results_df[results_df["Position"] == 1]
    if not winner_row_res.empty:
        w = winner_row_res.iloc[0]
        winner_abbrev = w.get("Abbreviation")
        winner_name = w.get("FullName", winner_abbrev)
        winner_team = w.get("TeamName")
        winner_team_color = w.get("TeamColor")
        if winner_team_color and not str(winner_team_color).startswith("#"):
            winner_team_color = f"#{winner_team_color}"
        if not winner_team_color:
            winner_team_color = get_team_color(winner_team)

fastest_overall = None
try:
    fastest_overall = session.laps.pick_fastest()
except Exception:
    pass
fastest_abbrev = fastest_time_str = fastest_compound = None
if fastest_overall is not None and pd.notna(fastest_overall.get("LapTime")):
    fastest_abbrev = fastest_overall.get("Driver")
    fastest_time_str = lap_time_str(fastest_overall)
    fastest_compound = fastest_overall.get("Compound")

try:
    total_race_laps_hero = int(session.laps["LapNumber"].dropna().max())
except Exception:
    total_race_laps_hero = 0

render_race_hero(
    grand_prix, year, total_race_laps_hero,
    winner_abbrev, winner_name, winner_team, winner_team_color,
    fastest_abbrev, fastest_time_str, fastest_compound,
)

# --- COMPACT KEY TAKEAWAYS + INLINE GUIDE POPOVER ---
top_speed_i, top_gainer_i, best_compound_i = compute_insights(session, drivers)
if top_speed_i or top_gainer_i or best_compound_i:
    col_ins, col_guide = st.columns([6, 1], vertical_alignment="center")
    with col_ins:
        render_insight_row(top_speed_i, top_gainer_i, best_compound_i)
    with col_guide:
        with st.popover("? Guide", use_container_width=True):
            st.markdown(
                f"**Speed Trace** — Peaks are straights ({TELEMETRY_CYAN}); dips are corners.\n\n"
                "**Throttle / Brake** — 100% throttle = full power; brake bars mark heavy braking zones.\n\n"
                "**Gear & Delta** — Negative delta means ahead of the comparison driver."
            )
            st.caption("Start with **Telemetry**, then explore Track Map heatmaps and Tire Degradation.")

# --- MINIMALIST TAB LAYOUT ---
tab_track, tab_stints, tab_telemetry, tab_positions, tab_deg, tab_standings, tab_teammates, tab_ideal = st.tabs([
    "Track", "Tires", "Telemetry", "Positions",
    "Degradation", "Standings", "Teammates", "Ideal Lap",
])


@st.fragment(run_every=None)
def render_track_tab():
    # Default to Race Winner (or Fastest Lap) instead of alphabetical ALB
    default_driver = (
        winner_abbrev if winner_abbrev in drivers
        else fastest_abbrev if fastest_abbrev in drivers
        else (drivers[0] if drivers else None)
    )
    default_idx = drivers.index(default_driver) if default_driver in drivers else 0

    col_map, col_info = st.columns([1.45, 1], gap="large")

    # --- LEFT: TRACK MAP ABOVE THE FOLD ---
    with col_map:
        c_ctrl1, c_ctrl2 = st.columns([1.2, 1], vertical_alignment="bottom")
        with c_ctrl1:
            map_mode = st.segmented_control(
                "View",
                ["Speed Heatmap", "Dominance"],
                default="Speed Heatmap",
                label_visibility="collapsed",
            ) or "Speed Heatmap"

        if map_mode == "Speed Heatmap":
            with c_ctrl2:
                map_driver = st.selectbox(
                    "Driver", drivers, index=default_idx, label_visibility="collapsed"
                )
            lap_1, tel = get_telemetry_for_driver(session, map_driver)

            if tel is not None and not tel.empty and "X" in tel.columns and "Y" in tel.columns:
                fig_heatmap = px.scatter(
                    tel,
                    x="X",
                    y="Y",
                    color="Speed",
                    color_continuous_scale="Turbo",
                    title=f"{map_driver} — {lap_time_str(lap_1)}",
                    labels={"Speed": "km/h"},
                )
                style_track_map(fig_heatmap)
                render_chart(fig_heatmap)
            elif tel is not None and not tel.empty:
                st.warning(f"GPS Track map coordinates (X, Y) are unavailable for {map_driver}.")
            else:
                st.warning(f"No lap or telemetry data available for {map_driver}.")

        else:
            with c_ctrl2:
                dom_cols = st.columns(2)
                dom_d1 = dom_cols[0].selectbox("Driver 1", drivers, index=default_idx, label_visibility="collapsed")
                second_idx = 1 if default_idx == 0 and len(drivers) > 1 else 0
                dom_d2 = dom_cols[1].selectbox("Driver 2", drivers, index=second_idx, label_visibility="collapsed")

            _, tel1 = get_telemetry_for_driver(session, dom_d1)
            _, tel2 = get_telemetry_for_driver(session, dom_d2)

            if (
                tel1 is not None and tel2 is not None and not tel1.empty and not tel2.empty
                and "X" in tel1.columns and "Y" in tel1.columns
                and "Distance" in tel1.columns and "Distance" in tel2.columns
                and "Speed" in tel1.columns and "Speed" in tel2.columns
            ):
                num_minisectors = 25
                total_dist = max(tel1['Distance'].max(), tel2['Distance'].max())
                sector_length = total_dist / num_minisectors

                tel1 = tel1.copy()
                tel2 = tel2.copy()
                tel1['Minisector'] = (tel1['Distance'] // sector_length).astype(int)
                tel2['Minisector'] = (tel2['Distance'] // sector_length).astype(int)

                d1_avg = tel1.groupby('Minisector')['Speed'].mean()
                d2_avg = tel2.groupby('Minisector')['Speed'].mean()

                faster_driver = {
                    sector: (dom_d1 if d1_avg.get(sector, 0) >= d2_avg.get(sector, 0) else dom_d2)
                    for sector in range(num_minisectors)
                }
                tel1['FasterDriver'] = tel1['Minisector'].map(faster_driver)

                palette = {dom_d1: "#FF1801", dom_d2: "#00D2BE"}
                fig_dom = px.scatter(
                    tel1,
                    x="X",
                    y="Y",
                    color="FasterDriver",
                    color_discrete_map=palette,
                    title=f"Minisector Dominance: {dom_d1} vs {dom_d2}",
                )
                style_track_map(fig_dom)
                render_chart(fig_dom)
            else:
                st.warning("Insufficient telemetry or GPS data for one or both drivers.")

    # --- RIGHT: COMPACT 2x2 STATS + INCIDENT SUMMARY ---
    lap_status = None
    incident_ranges = []
    with col_info:
        if 'TrackStatus' in session.laps.columns:
            lap_status = (
                session.laps.groupby('LapNumber')['TrackStatus']
                .agg(lambda s: s.value_counts().index[0] if not s.empty else '1')
                .reset_index()
            )
            lap_status['TrackStatus'] = lap_status['TrackStatus'].astype(str)

            def decode_status(code):
                code_str = str(code)
                if '5' in code_str: return "Red Flag"
                if '4' in code_str: return "Safety Car (SC)"
                if '6' in code_str or '7' in code_str: return "Virtual Safety Car (VSC)"
                if '2' in code_str: return "Yellow Flag"
                return "Clear / Green"

            lap_status['Event'] = lap_status['TrackStatus'].apply(decode_status)

            sc_laps = lap_status[lap_status['Event'] == "Safety Car (SC)"]['LapNumber'].nunique()
            vsc_laps = lap_status[lap_status['Event'] == "Virtual Safety Car (VSC)"]['LapNumber'].nunique()
            rf_laps = lap_status[lap_status['Event'] == "Red Flag"]['LapNumber'].nunique()
            total_race_laps = int(lap_status['LapNumber'].max()) if not lap_status.empty else 0

            def fmt_laps(n):
                return f"{n} Lap" if n == 1 else f"{n} Laps"

            r1_c1, r1_c2 = st.columns(2)
            r1_c1.metric("Total Laps", total_race_laps, border=True)
            r1_c2.metric("Safety Car", fmt_laps(sc_laps), delta="Neutralized" if sc_laps > 0 else "None", delta_color="off", border=True)

            r2_c1, r2_c2 = st.columns(2)
            r2_c1.metric("Virtual SC", fmt_laps(vsc_laps), delta="Neutralized" if vsc_laps > 0 else "None", delta_color="off", border=True)
            r2_c2.metric("Red Flags", fmt_laps(rf_laps), delta="Suspended" if rf_laps > 0 else "None", delta_color="off", border=True)

            neutralized = lap_status[lap_status['Event'] != "Clear / Green"].copy()
            if not neutralized.empty:
                neutralized['group'] = (
                    (neutralized['LapNumber'] != neutralized['LapNumber'].shift() + 1) |
                    (neutralized['Event'] != neutralized['Event'].shift())
                ).cumsum()

                for _, grp in neutralized.groupby('group'):
                    e_type = grp['Event'].iloc[0]
                    start_l = int(grp['LapNumber'].min())
                    end_l = int(grp['LapNumber'].max())
                    lap_label = f"Lap {start_l}" if start_l == end_l else f"Laps {start_l}–{end_l}"
                    incident_ranges.append(f"**{e_type}**: {lap_label}")

            st.markdown("##### Race Incidents")
            if incident_ranges:
                st.markdown(" • " + "  \n • ".join(incident_ranges))
            else:
                st.caption("Clean race — no SC, VSC, or Red Flag interruptions.")

    # --- FULL-WIDTH INCIDENT TIMELINE BELOW THE MAP ---
    if lap_status is not None and not lap_status.empty:
        status_colors = {
            "Clear / Green": "#00D2BE",
            "Yellow Flag": "#FFF200",
            "Virtual Safety Car (VSC)": "#FF9900",
            "Safety Car (SC)": "#FF3333",
            "Red Flag": "#8B0000",
        }
        lap_status['Dummy'] = 1
        fig_incidents = px.bar(
            lap_status,
            x='LapNumber',
            y='Dummy',
            color='Event',
            color_discrete_map=status_colors,
            title="Race Status by Lap",
            labels={'LapNumber': 'Lap Number'},
            height=150,
        )
        fig_incidents.update_yaxes(visible=False, showticklabels=False)
        fig_incidents.update_layout(
            template='plotly_dark',
            height=195,
            margin=dict(l=8, r=8, t=36, b=80),
            legend=dict(
                title_text="",
                orientation="h",
                yanchor="top",
                y=-0.85,
                xanchor="center",
                x=0.5,
            ),
        )
        render_chart(fig_incidents)


# 2. STINTS & TIRES
@st.fragment(run_every=None)
def render_stints_tab():
    st.subheader("Driver Stint Strategies & Tire Wear")

    selected_stint_drivers = st.multiselect(
        "Select Drivers to Display",
        options=drivers,
        default=drivers,
    )

    if not selected_stint_drivers:
        st.info("Please select at least one driver to display stints.")
        return

    stint_cols = ["Driver", "Stint", "Compound", "LapNumber", "TyreLife"]
    available_stint_cols = [c for c in stint_cols if c in session.laps.columns]
    stints_raw = session.laps[available_stint_cols].dropna(subset=["Stint", "Compound"]).copy()
    stints_raw = stints_raw[stints_raw["Driver"].isin(selected_stint_drivers)]

    agg_dict = {"StintLength": ("LapNumber", "count")}
    if "TyreLife" in stints_raw.columns:
        agg_dict["StartTyreLife"] = ("TyreLife", "min")
        agg_dict["EndTyreLife"] = ("TyreLife", "max")

    stints = stints_raw.groupby(["Driver", "Stint", "Compound"]).agg(**agg_dict).reset_index()

    if "StartTyreLife" in stints.columns:
        stints["StartTyreLife"] = stints["StartTyreLife"].round().astype("Int64")
        stints["EndTyreLife"] = stints["EndTyreLife"].round().astype("Int64")

    calculated_height = max(350, len(selected_stint_drivers) * 35)

    fig_stint = px.bar(
        stints,
        y="Driver",
        x="StintLength",
        color="Compound",
        orientation="h",
        title="Laps Driven Per Stint (Hover to view Tire Age & Wear)",
        color_discrete_map=compound_color_map(),
        height=calculated_height,
    )

    fig_stint.update_yaxes(type='category', dtick=1, categoryorder='total ascending')
    fig_stint.update_layout(template='plotly_dark', barmode='stack')

    render_chart(fig_stint)

    with st.expander("📋 View Detailed Stint & Tire Wear Data Table", expanded=False):
        st.dataframe(stints, width="stretch", hide_index=True)


# 3. CAR TELEMETRY
@st.fragment(run_every=None)
def render_telemetry_tab():
    st.subheader("Car Telemetry Analysis")

    session_fastest = None
    try:
        session_fastest = session.laps.pick_fastest()
    except Exception:
        pass

    if session_fastest is not None and pd.notna(session_fastest.get('LapTime')):
        fl_driver = session_fastest['Driver']
        fl_time_str = lap_time_str(session_fastest)
        fl_lap_num = int(session_fastest['LapNumber'])
        fl_compound = session_fastest.get('Compound', 'N/A')

        fl_col1, fl_col2, fl_col3 = st.columns([1.5, 1, 1])
        fl_col1.metric("🟣 Overall Fastest Lap", f"{fl_driver} ({fl_time_str})")
        fl_col2.metric("Lap Number", f"Lap {fl_lap_num}")
        fl_col3.metric("Tire Compound", fl_compound)
        st.divider()
    else:
        fl_driver = drivers[0] if drivers else None
        if fl_driver is None:
            st.warning("No drivers available in this session.")
            return

    col_mode, col_d1, col_d2 = st.columns([1, 1, 1])
    with col_mode:
        lap_mode = st.radio("Lap Selection Mode", ["Fastest Lap", "Select by Lap Number"])

    with col_d1:
        default_idx = drivers.index(fl_driver) if fl_driver in drivers else 0
        driver_1 = st.selectbox("Primary Driver", drivers, index=default_idx)

    with col_d2:
        driver_2 = st.selectbox(
            "Comparison Driver", drivers,
            index=1 if len(drivers) > 1 else 0,
            disabled=not st.session_state.get("compare_mode_tel", False),
        )
        compare_mode = st.checkbox("Compare with another driver", value=False, key="compare_mode_tel")

    selected_lap_num = None
    if lap_mode == "Select by Lap Number":
        lap_numbers = session.laps['LapNumber'].dropna()
        if lap_numbers.empty:
            st.warning("No lap numbers available in this session.")
            return
        max_laps = int(lap_numbers.max())
        selected_lap_num = st.slider("Select Lap Number", min_value=1, max_value=max_laps, value=1)

    mode_arg = "fastest" if lap_mode == "Fastest Lap" else "lap_number"

    lap_1, tel_1 = get_telemetry_for_driver(session, driver_1, mode_arg, selected_lap_num)

    if tel_1 is None or tel_1.empty:
        st.warning(f"No telemetry data found for {driver_1}.")
        return

    lap_desc_1 = f"Lap {lap_1['LapNumber']} ({lap_time_str(lap_1)})" if lap_1 is not None and lap_time_str(lap_1) else "Fastest Lap"
    c1 = get_driver_color(session, driver_1, fallback="#FF1801")

    if compare_mode:
        lap_2, tel_2 = get_telemetry_for_driver(session, driver_2, mode_arg, selected_lap_num)

        if tel_2 is None or tel_2.empty:
            st.warning(f"No telemetry data found for {driver_2}.")
            return

        lap_desc_2 = f"Lap {lap_2['LapNumber']} ({lap_time_str(lap_2)})" if lap_2 is not None and lap_time_str(lap_2) else "Fastest Lap"
        c2 = get_driver_color(session, driver_2, fallback="#00D2BE")
        if c1 == c2:
            c2 = "#FFFFFF"

        delta_time, delta_dist = compute_delta_time(tel_1, tel_2, (driver_1, driver_2))

        fig_tel = build_telemetry_figure(
            tel_1, tel_2,
            driver_1=driver_1, driver_2=driver_2,
            color_1=c1, color_2=c2,
            lap_desc_1=lap_desc_1, lap_desc_2=lap_desc_2,
            delta_time=delta_time, delta_dist=delta_dist,
        )
        render_chart(fig_tel)

        # --- COMPARISON CORNER APEX & BRAKING MATRIX ---
        st.markdown("---")
        st.subheader(f"🎯 Automated Corner Apex & Braking Dynamics: {driver_1} vs {driver_2}")
        st.caption("Algorithmic segmentation isolating corner apexes, braking markers, and throttle pickup locations.")

        corners_d1 = detect_corners(tel_1)
        corners_d2 = detect_corners(tel_2)

        if corners_d1 and corners_d2:
            comparison_records = []
            matched = match_corners_for_comparison(corners_d1, corners_d2)

            for idx, c1_item, c2_item in matched:
                speed_diff = c1_item['apex_speed'] - c2_item['apex_speed']
                brake_diff = c1_item['brake_dist'] - c2_item['brake_dist']
                throttle_diff = c1_item['throttle_dist'] - c2_item['throttle_dist']

                comparison_records.append({
                    "Corner": f"Turn {idx + 1}",
                    "Approx Distance": f"{int(c1_item['apex_dist'])} m",
                    f"{driver_1} Apex Speed": f"{c1_item['apex_speed']:.1f} km/h",
                    f"{driver_2} Apex Speed": f"{c2_item['apex_speed']:.1f} km/h",
                    "Apex Speed Delta": f"{speed_diff:+.1f} km/h ({driver_1 if speed_diff > 0 else driver_2})",
                    "Braking Advantage": f"{abs(brake_diff):.0f} m deeper ({driver_1 if brake_diff > 0 else driver_2})",
                    "Throttle Pickup": f"{abs(throttle_diff):.0f} m earlier ({driver_1 if throttle_diff < 0 else driver_2})",
                })

            if comparison_records:
                df_corners = pd.DataFrame(comparison_records)
                st.dataframe(df_corners, width="stretch", hide_index=True)
            else:
                st.info("No matching cornering zones found between drivers.")
        else:
            st.info("Insufficient cornering zones detected to build comparison dynamics matrix.")
    else:
        fig_single = build_telemetry_figure(
            tel_1,
            driver_1=driver_1,
            color_1=c1,
            lap_desc_1=lap_time_str(lap_1) if lap_1 is not None else "Fastest Lap",
        )
        render_chart(fig_single)

        # --- SOLO CORNER APEX & BRAKING BREAKDOWN ---
        st.markdown("---")
        st.subheader(f"🎯 Automated Corner Apex & Braking Markers: {driver_1}")
        st.caption("Algorithmic segmentation isolating corner apexes, braking markers, and throttle pickup locations for this lap.")

        solo_corners = detect_corners(tel_1)
        if solo_corners:
            solo_records = []
            for idx, c in enumerate(solo_corners):
                braking_zone_m = c['apex_dist'] - c['brake_dist']
                throttle_zone_m = c['throttle_dist'] - c['apex_dist']
                solo_records.append({
                    "Corner": f"Turn {idx + 1}",
                    "Braking Initiation": f"{int(c['brake_dist'])} m",
                    "Apex Distance": f"{int(c['apex_dist'])} m",
                    "Apex Speed": f"{c['apex_speed']:.1f} km/h",
                    "Braking Zone Length": f"{int(max(0, braking_zone_m))} m",
                    "Full Throttle Point": f"{int(c['throttle_dist'])} m (+{int(max(0, throttle_zone_m))}m from apex)",
                })

            df_solo = pd.DataFrame(solo_records)
            st.dataframe(df_solo, width="stretch", hide_index=True)
        else:
            st.info(f"No cornering zones identified for {driver_1}.")


# 4. RACE PROGRESSION
@st.fragment(run_every=None)
def render_positions_tab():
    st.subheader("Lap-by-Lap Position Changes")
    pos_data = session.laps[['LapNumber', 'Driver', 'Position']].dropna().copy()

    selected_drivers = st.multiselect("Highlight Drivers", drivers, default=drivers)
    filtered_pos = pos_data[pos_data['Driver'].isin(selected_drivers)]

    if filtered_pos.empty:
        st.info("Please select at least one driver to display position changes.")
        return

    fig_bump = px.line(filtered_pos, x="LapNumber", y="Position", color="Driver", markers=True,
                       title=f"Position Changes: {grand_prix} ({year})",
                       color_discrete_map=driver_line_colors(session, drivers))
    fig_bump.update_yaxes(autorange="reversed", dtick=1)
    fig_bump.update_xaxes(dtick=5)
    fig_bump.update_layout(template="plotly_dark", height=650)
    render_chart(fig_bump)


# 5. TIRE DEGRADATION ML MODEL
@st.fragment(run_every=None)
def render_deg_tab():
    st.subheader("Machine Learning: Tire Degradation & Stint Pace Predictor")
    st.caption("Fits an Ordinary Least Squares (OLS) Regression model on representative laps to isolate wear rate and predict stint cliff.")

    deg_driver = st.selectbox("Select Driver to Model", drivers, index=0)
    driver_all_laps = session.laps.pick_driver(deg_driver).copy()

    if driver_all_laps.empty:
        st.warning(f"No laps found for {deg_driver}.")
        return

    stint_overview = []
    for s_id, s_group in driver_all_laps.groupby('Stint'):
        if pd.isna(s_id):
            continue
        compound = s_group['Compound'].dropna().iloc[0] if 'Compound' in s_group.columns and not s_group['Compound'].dropna().empty else "UNKNOWN"
        total_laps = len(s_group)

        try:
            clean_count = len(s_group.pick_quicklaps().dropna(subset=['TyreLife', 'LapTime']))
        except Exception:
            clean_count = len(s_group.dropna(subset=['TyreLife', 'LapTime']))

        stint_overview.append({
            "Stint": int(s_id),
            "Compound": str(compound).upper(),
            "TotalLaps": total_laps,
            "CleanLaps": clean_count,
            "StartLap": int(s_group['LapNumber'].min()),
            "EndLap": int(s_group['LapNumber'].max()),
            "Status": "✅ Ready (≥4 Laps)" if clean_count >= 4 else "⚠️ Insufficient (<4 Laps)",
        })

    df_stints = pd.DataFrame(stint_overview).sort_values("Stint")

    if df_stints.empty:
        st.info(f"No stint records available for {deg_driver}.")
        return

    fig_ref = px.bar(
        df_stints,
        x="TotalLaps",
        y=df_stints["Stint"].astype(str),
        color="Compound",
        orientation="h",
        text=df_stints.apply(lambda r: f"Stint {r['Stint']}: {r['Compound']} ({r['CleanLaps']} Clean Laps) - {r['Status']}", axis=1),
        color_discrete_map=compound_color_map(),
        labels={"TotalLaps": "Laps Run in Stint", "y": "Stint"},
        title=f"📊 {deg_driver} Stint Overview & Model Eligibility",
    )
    fig_ref.update_layout(
        template="plotly_dark",
        height=180 + (len(df_stints) * 35),
        showlegend=True,
        yaxis=dict(autorange="reversed", title="Stint Number"),
    )
    fig_ref.update_traces(textposition='inside', insidetextanchor='start')
    render_chart(fig_ref)

    stint_options = df_stints['Stint'].tolist()
    stint_label_map = {
        row['Stint']: f"Stint {row['Stint']} — {row['Compound']} (Laps {row['StartLap']}–{row['EndLap']} | {row['CleanLaps']} Clean Laps) {row['Status']}"
        for _, row in df_stints.iterrows()
    }

    chosen_stint = st.selectbox(
        "Select Stint to Run Regression",
        options=stint_options,
        format_func=lambda s: stint_label_map.get(s, f"Stint {s}"),
    )

    stint_laps = driver_all_laps[driver_all_laps['Stint'] == chosen_stint].copy()
    try:
        stint_laps = stint_laps.pick_quicklaps().dropna(subset=['TyreLife', 'LapTime'])
    except Exception:
        stint_laps = stint_laps.dropna(subset=['TyreLife', 'LapTime'])

    if len(stint_laps) < 4:
        st.warning(f"⚠️ Stint {chosen_stint} only contains {len(stint_laps)} clean push lap(s). At least 4 clean laps are required to calculate regression without outlier distortion.")
        return

    compound_used = stint_laps['Compound'].iloc[0]
    stint_laps['LapTimeSeconds'] = stint_laps['LapTime'].dt.total_seconds()

    X = stint_laps[['TyreLife']].values
    y = stint_laps['LapTimeSeconds'].values

    model = LinearRegression()
    model.fit(X, y)

    deg_per_lap = model.coef_[0]
    base_pace = model.intercept_
    predictions = model.predict(X)
    r2 = r2_score(y, predictions)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tire Compound", compound_used)
    m2.metric("Base Pace (Fresh Tire)", f"{base_pace:.3f} s")
    m3.metric("Degradation Rate", f"+{deg_per_lap:.3f} s/lap" if deg_per_lap > 0 else f"{deg_per_lap:.3f} s/lap")
    m4.metric("Model Fit ($R^2$)", f"{r2:.2f}")

    fig_ml = go.Figure()
    fig_ml.add_trace(go.Scatter(
        x=stint_laps['TyreLife'], y=stint_laps['LapTimeSeconds'],
        mode='markers', name='Actual Lap Time',
        marker=dict(size=9, color="#00D2BE", line=dict(width=1, color="white")),
    ))

    line_x = np.linspace(float(X.min()), float(X.max()), 50).reshape(-1, 1)
    line_y = model.predict(line_x)

    fig_ml.add_trace(go.Scatter(
        x=line_x.flatten(), y=line_y,
        mode='lines', name=f'Fit: +{deg_per_lap:.3f}s / lap',
        line=dict(color="#FF1801", width=2.5, dash='dash'),
    ))

    fig_ml.update_layout(
        title=f"{deg_driver} Stint {chosen_stint} ({compound_used} Tires) Degradation Profile",
        xaxis_title="Tire Life (Laps)",
        yaxis_title="Lap Time (Seconds)",
        template="plotly_dark",
        height=520,
    )
    render_chart(fig_ml)

    st.markdown("#### Stint Extrapolation Simulator")
    current_max_life = int(X.max())
    sim_laps = st.slider(
        "Simulate pace if stint extended to tire age:",
        min_value=current_max_life + 1,
        max_value=current_max_life + 20,
        value=current_max_life + 5,
    )

    projected_lap_time = model.predict([[sim_laps]])[0]
    delta_from_base = projected_lap_time - base_pace

    st.info(
        f"💡 At **Lap {sim_laps}** on this set, projected pace is **{projected_lap_time:.3f} s** "
        f"(a drop-off of **{delta_from_base:.2f} s** compared to fresh rubber)."
    )


# 6. CHAMPIONSHIP STANDINGS
@st.fragment(run_every=None)
def render_standings_tab():
    st.subheader(f"Championship Standings after {grand_prix} ({year})")
    round_num = session.get_round_number()

    df_wdc, df_wcc = get_standings_after_race(year, round_num)

    # Offline Fallback: compute directly from session.results if API call misses
    if df_wdc is None or df_wcc is None or df_wdc.empty:
        res = session.results
        if res is not None and not res.empty and {'Position', 'TeamName'}.issubset(res.columns):
            res = res.copy()
            pts_map = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}

            if 'Points' not in res.columns or res['Points'].sum() == 0:
                res['Points'] = res['Position'].map(pts_map).fillna(0)

            wdc_list = []
            for _, r in res.iterrows():
                wdc_list.append({
                    "Pos": int(r['Position']) if pd.notna(r['Position']) else 99,
                    "Driver": r.get('FullName', r.get('Abbreviation', 'Unknown')),
                    "Team": r.get('TeamName', 'N/A'),
                    "Points": float(r.get('Points', 0)),
                    "Wins": 1 if r.get('Position') == 1 else 0,
                })
            df_wdc = pd.DataFrame(wdc_list).sort_values(by="Pos", ascending=True)

            wcc_df = res.groupby('TeamName')['Points'].sum().reset_index()
            wcc_df.columns = ['Team', 'Points']
            wcc_df['Wins'] = res[res['Position'] == 1]['TeamName'].value_counts().reindex(wcc_df['Team'], fill_value=0).values
            wcc_df = wcc_df.sort_values(by="Points", ascending=False).reset_index(drop=True)
            wcc_df['Pos'] = wcc_df.index + 1
            df_wcc = wcc_df[['Pos', 'Team', 'Points', 'Wins']]

    if df_wdc is not None and not df_wdc.empty:
        col_wdc, col_wcc = st.columns(2)
        with col_wdc:
            st.markdown("#### 🏎️ Drivers' Championship (WDC)")
            fig_wdc = px.bar(
                df_wdc.sort_values(by="Points", ascending=True),
                x="Points", y="Driver", orientation="h", text="Points",
                title="WDC Points", height=650, color="Points", color_continuous_scale="Purples",
            )
            fig_wdc.update_layout(template="plotly_dark", showlegend=False)
            render_chart(fig_wdc)

        with col_wcc:
            st.markdown("#### 🛠️ Constructors' Championship (WCC)")
            if df_wcc is not None and not df_wcc.empty:
                fig_wcc = px.bar(
                    df_wcc.sort_values(by="Points", ascending=True),
                    x="Points", y="Team", orientation="h", text="Points",
                    title="WCC Points", height=650, color="Points", color_continuous_scale="Reds",
                )
                fig_wcc.update_layout(template="plotly_dark", showlegend=False)
                render_chart(fig_wcc)
            else:
                st.info("Constructor standings are unavailable for this round.")

        exp_wdc, exp_wcc = st.columns(2)
        with exp_wdc:
            with st.expander("View Full WDC Table"):
                st.dataframe(df_wdc[["Pos", "Driver", "Team", "Points", "Wins"]], hide_index=True, width="stretch")
        with exp_wcc:
            if df_wcc is not None and not df_wcc.empty:
                with st.expander("View Full WCC Table"):
                    st.dataframe(df_wcc[["Pos", "Team", "Points", "Wins"]], hide_index=True, width="stretch")
    else:
        st.info("Championship standings are unavailable for this round.")


# 7. TEAMMATE BATTLE
@st.fragment(run_every=None)
def render_teammates_tab():
    st.subheader("⚔️ Teammate Head-to-Head Battle")

    results_df = session.results
    if results_df is None or results_df.empty or not {'TeamName', 'Abbreviation'}.issubset(results_df.columns):
        st.info("No paired teammate data available for this session.")
        return

    laps_df = session.laps

    team_counts = results_df.groupby('TeamName')['Abbreviation'].nunique()
    valid_teams = team_counts[team_counts >= 2].index.tolist()

    if not valid_teams:
        st.info("No paired teammate data available for this session.")
        return

    selected_team = st.selectbox("Select Team to Compare", valid_teams)
    team_drivers = results_df[results_df['TeamName'] == selected_team]['Abbreviation'].unique().tolist()[:2]
    d1, d2 = team_drivers[0], team_drivers[1]

    info_d1 = results_df[results_df['Abbreviation'] == d1].iloc[0]
    info_d2 = results_df[results_df['Abbreviation'] == d2].iloc[0]

    clean_laps = laps_df[laps_df['PitInTime'].isna() & laps_df['PitOutTime'].isna()].copy()
    clean_laps['LapTimeSeconds'] = clean_laps['LapTime'].apply(
        lambda x: x.total_seconds() if pd.notna(x) and hasattr(x, 'total_seconds') else None
    )

    d1_laps = clean_laps[clean_laps['Driver'] == d1]
    d2_laps = clean_laps[clean_laps['Driver'] == d2]

    d1_best = d1_laps['LapTimeSeconds'].min() if not d1_laps.empty else None
    d2_best = d2_laps['LapTimeSeconds'].min() if not d2_laps.empty else None

    # --- HEAD-TO-HEAD STAT CARDS (constructor-colored) ---
    team_color = get_team_color(selected_team, fallback="#FF5733")

    def _h2h_stats(drv, info, best, own_laps):
        avg = own_laps['LapTimeSeconds'].mean() if not own_laps.empty and own_laps['LapTimeSeconds'].notna().any() else None
        return {
            "finish": int(info.get('Position')) if pd.notna(info.get('Position')) else 0,
            "grid": int(info.get('GridPosition')) if pd.notna(info.get('GridPosition')) else 0,
            "points": float(info.get('Points', 0) or 0),
            "fastest": fmt_lap_time(best),
            "avg_pace": fmt_lap_time(avg),
        }

    render_h2h_cards(
        d1, d2,
        _h2h_stats(d1, info_d1, d1_best, d1_laps),
        _h2h_stats(d2, info_d2, d2_best, d2_laps),
        team_color,
    )

    merged_laps = pd.concat([d1_laps, d2_laps])
    if not merged_laps.empty and merged_laps['LapTimeSeconds'].notna().any():
        fig_battle = px.line(
            merged_laps,
            x='LapNumber',
            y='LapTimeSeconds',
            color='Driver',
            title=f"Race Pace Comparison: {d1} vs {d2} ({selected_team})",
            labels={'LapNumber': 'Lap Number', 'LapTimeSeconds': 'Lap Time (seconds)'},
            color_discrete_map=driver_line_colors(session, [d1, d2]),
        )
        fig_battle.update_layout(template='plotly_dark', hovermode='x unified')
        render_chart(fig_battle)

        p1 = d1_laps[['LapNumber', 'LapTimeSeconds']].rename(columns={'LapTimeSeconds': 'T1'})
        p2 = d2_laps[['LapNumber', 'LapTimeSeconds']].rename(columns={'LapTimeSeconds': 'T2'})
        delta_df = pd.merge(p1, p2, on='LapNumber').dropna()

        if not delta_df.empty:
            delta_df['Delta'] = delta_df['T2'] - delta_df['T1']
            fig_delta = px.bar(
                delta_df,
                x='LapNumber',
                y='Delta',
                title=f"Pace Delta per Lap: positive = {d1} faster, negative = {d2} faster",
                labels={'LapNumber': 'Lap Number', 'Delta': f'Gap (s) [{d2} - {d1}]'},
                color='Delta',
                color_continuous_scale='RdYlBu',
            )
            fig_delta.update_layout(template='plotly_dark')
            render_chart(fig_delta)

    # --- STINT PACE BY COMPOUND ---
    st.markdown("---")
    st.subheader("🛞 Stint Pace by Tire Compound")
    stint_pace = clean_laps[clean_laps['Driver'].isin([d1, d2])].dropna(subset=['Stint'])
    if not stint_pace.empty and 'Compound' in stint_pace.columns and stint_pace['LapTimeSeconds'].notna().any():
        fig_stint_pace = px.bar(
            stint_pace.groupby(['Driver', 'Stint', 'Compound'], as_index=False)['LapTimeSeconds'].mean(),
            x='Stint', y='LapTimeSeconds', color='Driver',
            barmode='group',
            title=f"Average Lap Time per Stint: {d1} vs {d2}",
            labels={'LapTimeSeconds': 'Avg Lap Time (s)', 'Stint': 'Stint'},
            color_discrete_map=driver_line_colors(session, [d1, d2]),
        )
        fig_stint_pace.update_layout(template='plotly_dark')
        render_chart(fig_stint_pace)
    else:
        st.info("No stint pace data available for this pair.")

    st.info(
        f"⚡ Want the trace overlays? Head to the **📈 Speed Telemetry** tab and enable "
        f"**Compare with another driver** to see {d1} vs {d2} speed/throttle/brake traces "
        f"and the lap time delta."
    )


# 8. THEORETICAL OPTIMAL LAP ANALYZER
@st.fragment(run_every=None)
def render_ideal_tab():
    st.subheader("⏱️ Theoretical Optimal Lap vs. Actual Best")
    st.caption("Analyzes sector-by-sector execution and speed-trap performance across all race laps to calculate the driver's ultimate potential lap.")

    col_id_d, col_id_mode = st.columns([1, 1])
    with col_id_d:
        ideal_driver = st.selectbox("Select Driver to Analyze", drivers, key="ideal_driver_select")
    with col_id_mode:
        analysis_scope = st.radio("Benchmark Pool", ["Driver Personal Best", "Full Grid Best (Ultimate Lap)"], horizontal=True)

    try:
        pool_laps = session.laps.pick_quicklaps().copy() if analysis_scope == "Full Grid Best (Ultimate Lap)" else session.laps.pick_driver(ideal_driver).pick_quicklaps().copy()
        driver_push_laps = session.laps.pick_driver(ideal_driver).pick_quicklaps().copy()
    except Exception:
        pool_laps = pd.DataFrame()
        driver_push_laps = pd.DataFrame()

    for s in ['Sector1Time', 'Sector2Time', 'Sector3Time']:
        if s in pool_laps.columns:
            pool_laps[f'{s}_s'] = pool_laps[s].apply(lambda x: x.total_seconds() if pd.notna(x) and hasattr(x, 'total_seconds') else None)
        if s in driver_push_laps.columns:
            driver_push_laps[f'{s}_s'] = driver_push_laps[s].apply(lambda x: x.total_seconds() if pd.notna(x) and hasattr(x, 'total_seconds') else None)

    has_sectors = all(f'{s}_s' in pool_laps.columns and pool_laps[f'{s}_s'].notna().any() for s in ['Sector1Time', 'Sector2Time', 'Sector3Time'])

    if not (has_sectors and not driver_push_laps.empty):
        st.info(f"Sector timing splits are not recorded in this session for {ideal_driver}.")
        return

    best_s1 = pool_laps['Sector1Time_s'].min()
    best_s2 = pool_laps['Sector2Time_s'].min()
    best_s3 = pool_laps['Sector3Time_s'].min()
    theoretical_lap_time = best_s1 + best_s2 + best_s3

    fastest_lap = None
    try:
        fastest_lap = session.laps.pick_driver(ideal_driver).pick_fastest()
    except Exception:
        pass

    if fastest_lap is not None and pd.notna(fastest_lap.get('LapTime')):
        actual_lap_time = fastest_lap['LapTime'].total_seconds()
    else:
        # Guarded fallbacks: a valid sector row must exist before reading it
        valid = driver_push_laps.dropna(subset=['LapTime'])
        if valid.empty:
            st.info(f"No completed laps with sector times for {ideal_driver}.")
            return
        fastest_lap = valid.iloc[0]
        actual_lap_time = fastest_lap['LapTime'].total_seconds()

    act_s1 = fastest_lap['Sector1Time'].total_seconds() if 'Sector1Time' in fastest_lap.index and pd.notna(fastest_lap.get('Sector1Time')) else None
    act_s2 = fastest_lap['Sector2Time'].total_seconds() if 'Sector2Time' in fastest_lap.index and pd.notna(fastest_lap.get('Sector2Time')) else None
    act_s3 = fastest_lap['Sector3Time'].total_seconds() if 'Sector3Time' in fastest_lap.index and pd.notna(fastest_lap.get('Sector3Time')) else None

    if any(v is None for v in (act_s1, act_s2, act_s3)):
        st.info(f"Sector timing splits are not recorded for {ideal_driver}'s fastest lap.")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Actual Fastest Lap", fmt_lap_time(actual_lap_time), f"Lap {int(fastest_lap['LapNumber'])}")
    with k2:
        st.metric("Theoretical Ideal Lap", fmt_lap_time(theoretical_lap_time), f"Sum of Best S1+S2+S3")
    with k3:
        delta_gap = actual_lap_time - theoretical_lap_time
        st.metric("Potential Time Gain", f"-{delta_gap:.3f} s", delta_color="inverse")
    with k4:
        efficiency = (theoretical_lap_time / actual_lap_time * 100)
        st.metric("Execution Efficiency", f"{efficiency:.2f}%")

    sec_breakdown = pd.DataFrame({
        "Sector": ["Sector 1", "Sector 2", "Sector 3"],
        "Actual Best Lap": [act_s1, act_s2, act_s3],
        "Theoretical Best": [best_s1, best_s2, best_s3],
    })
    sec_breakdown["Time Lost (s)"] = (sec_breakdown["Actual Best Lap"] - sec_breakdown["Theoretical Best"]).round(3)
    sec_breakdown["Efficiency (%)"] = ((sec_breakdown["Theoretical Best"] / sec_breakdown["Actual Best Lap"]) * 100).round(2)

    col_chart1, col_chart2 = st.columns([1.2, 1])

    with col_chart1:
        fig_sec = px.bar(
            sec_breakdown,
            x="Sector",
            y="Time Lost (s)",
            text="Time Lost (s)",
            title=f"Time Deficit by Sector vs Ideal ({ideal_driver})",
            color="Time Lost (s)",
            color_continuous_scale="Reds",
        )
        fig_sec.update_traces(texttemplate='%{text:.3f}s', textposition='outside')
        fig_sec.update_layout(template="plotly_dark", height=420)
        render_chart(fig_sec)

    with col_chart2:
        st.markdown("#### ⚡ Sector Benchmark Summary")
        st.dataframe(
            sec_breakdown.style.format({
                "Actual Best Lap": "{:.3f}s",
                "Theoretical Best": "{:.3f}s",
                "Time Lost (s)": "+{:.3f}s",
                "Efficiency (%)": "{:.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

        if delta_gap > 0:
            worst_sec = sec_breakdown.sort_values(by="Time Lost (s)", ascending=False).iloc[0]["Sector"]
            st.info(f"💡 **Analysis:** The largest deficit occurred in **{worst_sec}**, costing **{sec_breakdown['Time Lost (s)'].max():.3f}s** compared to optimal sector pace.")
        else:
            st.success("🎯 **Flawless Execution:** The driver matched all optimal sectors on their fastest lap!")

    # Telemetry Speed Overlay along the actual fastest lap
    tel = None
    if fastest_lap is not None:
        _, tel = get_telemetry_for_driver(session, ideal_driver)

    if tel is not None and not tel.empty and 'Distance' in tel.columns and 'Speed' in tel.columns:
        st.markdown("---")
        st.markdown(f"#### 🔍 Speed Profile on Driver's Fastest Lap ({fmt_lap_time(actual_lap_time)})")
        fig_tel_ideal = px.line(
            tel,
            x="Distance",
            y="Speed",
            title=f"{ideal_driver} Speed Trace with Sector Markers",
            labels={"Distance": "Track Distance (m)", "Speed": "Speed (km/h)"},
        )
        fig_tel_ideal.update_traces(line=dict(color="#00D2BE", width=2))
        fig_tel_ideal.update_layout(template="plotly_dark", height=350, hovermode="x unified")
        render_chart(fig_tel_ideal)


with tab_track:
    render_track_tab()
with tab_stints:
    render_stints_tab()
with tab_telemetry:
    render_telemetry_tab()
with tab_positions:
    render_positions_tab()
with tab_deg:
    render_deg_tab()
with tab_standings:
    render_standings_tab()
with tab_teammates:
    render_teammates_tab()
with tab_ideal:
    render_ideal_tab()
