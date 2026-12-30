"""Data loading layer: cached, column-pruned Parquet access, unified Grand Prix
alias matching, and a lazy MockSession that mirrors the FastF1 session interface
used by the dashboard."""

import os

import pandas as pd
import requests
import streamlit as st

SHOWCASE_DIR = "showcase_data"

# Only the columns the dashboard actually reads; keeps cached Parquet frames small.
LAPS_COLUMNS = [
    "Time", "Driver", "LapTime", "LapNumber", "Stint", "PitOutTime", "PitInTime",
    "Sector1Time", "Sector2Time", "Sector3Time", "SpeedI1", "SpeedI2", "SpeedFL",
    "SpeedST", "IsPersonalBest", "Compound", "TyreLife", "Team", "TrackStatus",
    "Position",
]
RESULTS_COLUMNS = [
    "Abbreviation", "FullName", "TeamName", "Position", "ClassifiedPosition",
    "GridPosition", "Q1", "Q2", "Q3", "Status", "Points",
]
TELEMETRY_COLUMNS = [
    "Distance", "Speed", "Throttle", "Brake", "nGear", "X", "Y", "Time", "Driver",
]

GP_ALIASES = {
    "hungarian": ["hungary", "hungaroring", "hungarian"],
    "italian": ["monza", "italy", "italian"],
    "spanish": ["spain", "madrid", "catalunya", "barcelona", "spanish"],
    "dutch": ["dutch", "zandvoort", "netherlands"],
    "azerbaijan": ["baku", "azerbaijan"],
    "bahrain": ["bahrain", "sakhir", "malaysia", "sepang"],
    "british": ["silverstone", "british", "britain"],
    "belgian": ["spa", "belgian", "belgium"],
    "singapore": ["singapore", "marina", "marina_bay"],
    "japanese": ["suzuka", "japan", "japanese"],
    "australian": ["albert_park", "melbourne", "australia", "australian"],
    "monaco": ["monaco", "monte_carlo"],
    "canadian": ["montreal", "gilles_villeneuve", "canada", "canadian"],
    "austrian": ["red_bull_ring", "spielberg", "austria", "austrian"],
    "united_states": ["cota", "austin", "usa", "united_states"],
    "mexico_city": ["mexico", "hermanos_rodriguez", "mexico_city"],
    "sao_paulo": ["interlagos", "brazil", "sao_paulo"],
    "las_vegas": ["vegas", "las_vegas"],
    "qatar": ["losail", "lusail", "qatar"],
    "abu_dhabi": ["yas_marina", "abu_dhabi", "united_arab_emirates"],
}

OFFICIAL_CONSTRUCTOR_COLORS = {
    "Ferrari": "#E8002D",
    "Red Bull Racing": "#3671C6",
    "McLaren": "#FF8000",
    "Mercedes": "#27F4D2",
    "Aston Martin": "#229971",
    "Alpine": "#0093CC",
    "Williams": "#64C4FF",
    "RB": "#6692FF",
    "Kick Sauber": "#52E252",
    "Sauber": "#52E252",
    "Haas F1 Team": "#B6BABD",
    "Haas": "#B6BABD",
}

COMPOUND_COLORS = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFF200",
    "HARD": "#FFFFFF",
    "INTERMEDIATE": "#39B54A",
    "WET": "#00AEEF",
    "UNKNOWN": "#888888",
}


# ---------------------------------------------------------------------------
# Shared GP alias matching
# ---------------------------------------------------------------------------

def gp_display_name(slug_clean: str) -> str:
    """Map a cleaned filename slug (e.g. 'hungary') to an official GP name."""
    canonical = _match_canonical(slug_clean)
    if canonical is None:
        return f"{slug_clean.replace('_', ' ').title()} Grand Prix"
    if canonical == "hungarian":
        return "Hungarian Grand Prix"
    if canonical == "italian":
        return "Italian Grand Prix"
    if canonical == "spanish":
        return "Spanish Grand Prix"
    if canonical == "dutch":
        return "Dutch Grand Prix"
    if canonical == "azerbaijan":
        return "Azerbaijan Grand Prix"
    if canonical == "bahrain":
        # The 2026 Bahrain Grand Prix was hosted at Sepang, Malaysia
        return "Bahrain Grand Prix (Malaysia)"
    if canonical == "sao_paulo":
        return "São Paulo Grand Prix"
    return f"{canonical.replace('_', ' ').title()} Grand Prix"


def _ascii_fold(s: str) -> str:
    """Fold accented characters to ASCII so 'São Paulo' matches 'sao_paulo'."""
    import unicodedata

    return (
        unicodedata.normalize("NFKD", str(s))
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
        .strip()
        .replace(" ", "_")
    )


def _match_canonical(key: str):
    """Return the canonical GP key whose aliases match *key*, or None."""
    key = _ascii_fold(key)
    if not key:
        return None
    for canonical, aliases in GP_ALIASES.items():
        if key in aliases or canonical == key or any(_ascii_fold(a) in key for a in aliases):
            return canonical
    return None


def _slug_from_laps_filename(filename: str, year: int) -> str:
    """'2026_15_azerbaijan_laps.parquet' -> ('azerbaijan', 15)."""
    slug_part = filename.replace(f"{year}_", "", 1).replace("_laps.parquet", "")
    parts = slug_part.split("_")
    round_num = next((int(p) for p in parts if p.isdigit()), None)
    slug_clean = "_".join(p for p in parts if not p.isdigit())
    return slug_clean, round_num


def _slug_sort_key(filename: str):
    """Deterministic ordering: numbered round files (2026_15_azerbaijan) sort
    after unnumbered duplicates (2026_azerbaijan) so the numbered, more
    specific dataset wins the 'prefer last match' lookup."""
    digits = [p for p in filename.split("_") if p.isdigit()]
    return (len(digits), filename)


@st.cache_data(ttl=3600, show_spinner=False)
def get_available_gps(selected_year: int):
    """Offline-first GP discovery over showcase_data/, with live schedule fallback.

    Scans every {year}_*_laps.parquet file (excluding _quali_ files, which are
    selected via the Session Type radio button) and includes each unique Grand
    Prix in the dropdown. Sorted chronologically by round number when present
    in the filename (2026_11_... through 2026_24_...); unnumbered/custom
    showcase datasets (e.g. 2026_malaysia_laps.parquet) sort cleanly after the
    numbered rounds. Numbered files also win over unnumbered duplicates of the
    same race.
    """
    entries = []  # (round_number, display_name)
    seen_rounds = {}
    if os.path.exists(SHOWCASE_DIR):
        for f in os.listdir(SHOWCASE_DIR):
            if not (f.startswith(f"{selected_year}_") and f.endswith("_laps.parquet")):
                continue
            if "_quali_" in f.lower():
                continue
            slug_clean, round_num = _slug_from_laps_filename(f, selected_year)
            name = gp_display_name(slug_clean)
            # Numbered datasets take precedence over unnumbered duplicates of
            # the same GP (2026_16_bahrain over 2026_bahrain).
            if name in seen_rounds:
                prev = seen_rounds[name]
                if prev is not None and (round_num is None or round_num == prev):
                    continue
                # unnumbered duplicate already recorded: replace it
                entries = [(r, n) for r, n in entries if n != name]
            seen_rounds[name] = round_num
            entries.append((round_num, name))

    if entries:
        # Sort: numbered rounds chronologically ascending, unnumbered files
        # after them (stably, preserving scan order among themselves).
        entries.sort(key=lambda e: (e[0] is None, e[0] if e[0] is not None else 0, e[1]))
        names = [name for _, name in entries]
        return names, len(names) - 1

    import fastf1
    try:
        schedule = fastf1.get_event_schedule(selected_year)
        gp_events = schedule[schedule["RoundNumber"] > 0]
        return gp_events["EventName"].tolist(), 0
    except Exception:
        return [
            "Hungarian Grand Prix", "Dutch Grand Prix", "Italian Grand Prix",
            "Spanish Grand Prix", "Azerbaijan Grand Prix", "Bahrain Grand Prix",
        ], 0


# ---------------------------------------------------------------------------
# Cached, column-pruned Parquet readers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _read_parquet(path: str, columns):
    """Read a Parquet file with strict column pruning.

    Missing columns are dropped from the request so datasets written with
    older schemas still load; a read failure raises so callers can surface it
    instead of silently falling through to the live API.
    """
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    if columns is not None:
        available = [c for c in columns if c in schema.names]
    else:
        available = None
    if columns is not None and not available:
        raise ValueError(f"No requested columns found in {path}")
    return pd.read_parquet(path, columns=available)


@st.cache_data(show_spinner=False)
def load_laps(year: int, grand_prix: str, session_type: str = "R"):
    """Return the pruned laps DataFrame for the selected GP, or None."""
    base = _find_offline_base(year, grand_prix, session_type=session_type)
    if base is None:
        return None
    try:
        df = _read_parquet(os.path.join(SHOWCASE_DIR, f"{base}_laps.parquet"), LAPS_COLUMNS)
        timedelta_cols = {
            "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
            "Time", "PitOutTime", "PitInTime",
        }
        for col in timedelta_cols:
            if col in df.columns and not pd.api.types.is_timedelta64_dtype(df[col]):
                df[col] = pd.to_timedelta(pd.to_numeric(df[col], errors="coerce"), unit="s")

        if {"Driver", "LapNumber"}.issubset(df.columns):
            df = df.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)

            # Synthesize Stint number if missing (OpenF1 exports omit Stint)
            if "Stint" not in df.columns:
                comp = df["Compound"].fillna("UNKNOWN") if "Compound" in df.columns else pd.Series("UNKNOWN", index=df.index)
                prev_comp = comp.groupby(df["Driver"]).shift(1).fillna(comp)
                tyre_reset = (
                    pd.to_numeric(df["TyreLife"], errors="coerce").groupby(df["Driver"]).diff().fillna(1) <= 0
                    if "TyreLife" in df.columns
                    else pd.Series(False, index=df.index)
                )
                stint_change = (comp != prev_comp) | tyre_reset
                df["Stint"] = stint_change.groupby(df["Driver"]).cumsum() + 1

            # 1. Cumulative session Time per driver (needed to rank lap-by-lap Position)
            if "Time" not in df.columns and "LapTime" in df.columns:
                df["Time"] = df.groupby("Driver")["LapTime"].cumsum()

            # 2. Lap-by-lap Position (ranked by cumulative elapsed Time on each LapNumber)
            if "Position" not in df.columns:
                if "Time" in df.columns and df["Time"].notna().any():
                    df["Position"] = df.groupby("LapNumber")["Time"].rank(method="min", ascending=True)
                else:
                    df["Position"] = pd.NA

            # 3. IsPersonalBest flag (used by Fastest Lap Hero pill & Ideal Lap tab)
            if "IsPersonalBest" not in df.columns and "LapTime" in df.columns:
                valid_lt = df["LapTime"].where(df["LapTime"].notna())
                cum_best = valid_lt.groupby(df["Driver"]).cummin()
                df["IsPersonalBest"] = (valid_lt == cum_best) & valid_lt.notna()

        # Guarantee every expected FastF1 LAPS_COLUMNS column exists with proper dtype
        for col in LAPS_COLUMNS:
            if col not in df.columns:
                if col in timedelta_cols:
                    df[col] = pd.Series(pd.NaT, index=df.index, dtype="timedelta64[ns]")
                elif col == "TrackStatus":
                    df[col] = "1"
                elif col == "IsPersonalBest":
                    df[col] = False
                else:
                    df[col] = pd.NA

        # Infer PitInTime / PitOutTime from Stint transitions if all NaT (for clean-lap filters)
        if df["PitInTime"].isna().all() and df["PitOutTime"].isna().all() and "Stint" in df.columns:
            stint_changed = df.groupby("Driver")["Stint"].diff().fillna(0) > 0
            df.loc[stint_changed, "PitOutTime"] = df.loc[stint_changed, "Time"]
            pit_in_
