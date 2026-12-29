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
    in the filename; unnumbered/custom showcase datasets sort after numbered
    rounds. Numbered files also win over unnumbered duplicates of the same race.
    """
    entries = []  # (round_number, display_name)
    seen_rounds = {}
    if os.path.exists(SHOWCASE_DIR):
        for f in os.listdir(SHOWCASE_DIR):
            f_lower = f.lower()
            if not (f_lower.startswith(f"{selected_year}_") and f_lower.endswith("_laps.parquet")):
                continue
            if "_quali_" in f_lower:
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
            pit_in_mask = stint_changed.shift(-1, fill_value=False) & (df["Driver"] == df["Driver"].shift(-1))
            df.loc[pit_in_mask, "PitInTime"] = df.loc[pit_in_mask, "Time"]

        return df
    except Exception as e:
        st.error(f"Parquet load error in load_laps: {e}")
        return None


@st.cache_data(show_spinner=False)
def load_results(year: int, grand_prix: str, session_type: str = "R"):
    """Return the pruned results DataFrame for the selected GP, or None."""
    base = _find_offline_base(year, grand_prix, session_type=session_type)
    if base is None:
        return None
    try:
        df = _read_parquet(os.path.join(SHOWCASE_DIR, f"{base}_results.parquet"), RESULTS_COLUMNS)
        for col in ("Q1", "Q2", "Q3"):
            if col in df.columns and not pd.api.types.is_timedelta64_dtype(df[col]):
                df[col] = pd.to_timedelta(pd.to_numeric(df[col], errors="coerce"), unit="s")
        return df
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_telemetry(year: int, grand_prix: str, session_type: str = "R"):
    """Return the pruned telemetry DataFrame for the selected GP, or None."""
    base = _find_offline_base(year, grand_prix, session_type=session_type)
    if base is None:
        return None
    path = os.path.join(SHOWCASE_DIR, f"{base}_telemetry.parquet")
    if not os.path.exists(path):
        return None
    try:
        return _read_parquet(path, TELEMETRY_COLUMNS)
    except Exception:
        return None


def _find_offline_base(year: int, grand_prix: str, session_type: str = "R"):
    """Resolve a GP name to a deterministic offline base slug (or None).

    Scans sorted(); numbered round files sort last and overwrite unnumbered
    duplicates, so 2026_15_azerbaijan_* is preferred over 2026_azerbaijan_*.

    session_type='R' matches only race files (2026_15_azerbaijan_laps.parquet);
    session_type='Q' matches only quali files (2026_15_azerbaijan_quali_laps.
    parquet). Quali files also end with '_laps.parquet', so the race scan
    must exclude the '_quali_' suffix explicitly to keep Race mode stable.
    """
    gp_clean = _ascii_fold(str(grand_prix).replace("Grand Prix", ""))
    canonical = _match_canonical(gp_clean)
    search_terms = {gp_clean}
    if canonical is not None:
        search_terms.update(GP_ALIASES[canonical])
        search_terms.add(canonical)

    if not os.path.exists(SHOWCASE_DIR):
        return None

    matched_base = None
    for f in sorted(os.listdir(SHOWCASE_DIR), key=_slug_sort_key):
        f_lower = f.lower()
        if not (f_lower.startswith(f"{year}_") and f_lower.endswith("_laps.parquet")):
            continue
        is_quali = "_quali_" in f_lower
        if session_type == "Q" and not is_quali:
            continue
        if session_type == "R" and is_quali:
            continue
        if any(term in f_lower for term in search_terms):
            matched_base = f.replace("_laps.parquet", "")
    return matched_base


# ---------------------------------------------------------------------------
# Session facade: offline MockSession + live FastF1 in one interface
# ---------------------------------------------------------------------------

class SessionFacade:
    """Uniform interface over offline Parquet data and live FastF1 sessions.

    Laps are always loaded; results and telemetry load lazily and are cached
    via module-level loaders, so unvisited tabs never pay for their data.
    """

    def __init__(self, year: int, grand_prix: str, source: str, live_session=None,
                 session_type: str = "R"):
        self.year = year
        self.grand_prix = grand_prix
        self.session_type = session_type
        self.source = source  # "offline" or "live"
        self._live = live_session
        if live_session is not None:
            self.laps = live_session.laps
        else:
            laps_df = load_laps(year, grand_prix, session_type=session_type)
            if laps_df is None:
                raise ValueError(
                    f"No offline Parquet data found for {year} {grand_prix} "
                    f"(session_type={session_type})"
                )
            from fastf1.core import Laps
            self.laps = Laps(laps_df)

    @property
    def results(self):
        if self._live is not None:
            return self._live.results
        if not hasattr(self, "_results"):
            res = load_results(self.year, self.grand_prix, session_type=self.session_type)
            self._results = res if res is not None else pd.DataFrame()
        return self._results

    @property
    def telemetry(self):
        if self._live is not None:
            return self._live.telemetry
        if not hasattr(self, "_telemetry"):
            tel = load_telemetry(self.year, self.grand_prix, session_type=self.session_type)
            self._telemetry = tel if tel is not None else pd.DataFrame()
        return self._telemetry

    @property
    def event(self):
        if self._live is not None:
            return self._live.event
        if not hasattr(self, "_event"):
            base = _find_offline_base(self.year, self.grand_prix, session_type=self.session_type)
            round_num = 1
            if base:
                for part in base.split("_"):
                    if part.isdigit() and int(part) != self.year:
                        round_num = int(part)
                        break
            self._event = {"RoundNumber": round_num}
        return self._event

    def get_round_number(self):
        """RoundNumber as int, safe for both dict events and FastF1 Event objects."""
        ev = self.event
        try:
            if hasattr(ev, "get"):  # plain dict (offline)
                return int(ev.get("RoundNumber", 1))
            return int(getattr(ev, "RoundNumber", 1))
        except (TypeError, ValueError):
            return 1

    def get_driver_telemetry(self, driver_abbr):
        """Best-effort telemetry for one driver (offline store or live session)."""
        if self._live is not None:
            try:
                return self._live.get_driver_telemetry(driver_abbr)
            except Exception:
                return None
        tel = self.telemetry
        if tel is None or tel.empty or "Driver" not in tel.columns:
            return None
        driver_data = tel[tel["Driver"] == str(driver_abbr)]
        if driver_data.empty:
            return None
        from fastf1.core import Telemetry
        return Telemetry(driver_data)

    @property
    def is_offline(self):
        return self._live is None


def load_session(year: int, grand_prix: str, session_type: str = "R") -> tuple:
    """Load the offline SessionFacade when Parquet data exists; otherwise fall
    back to the live FastF1 session. Returns (facade, error_message).

    session_type: 'R' (Race) or 'Q' (Qualifying). A GP whose Qualifying
    hasn't been exported yet still loads when a live FastF1 qualifying
    session is available; the returned (None, error) pair lets the app show
    a dedicated "no quali data" message instead of breaking the GP list.

    Deliberately NOT cached via st.cache_data: no session object (MockSession
    or FastF1) passes through the pickling cache. Offline builds are cheap
    because they only reference the individually cached pruned DataFrames, and
    the result is memoized in st.session_state so sidebar widget reruns don't
    rebuild it (live loads additionally reuse FastF1's own disk cache).
    """
    cache_key = (year, grand_prix, session_type)
    cache = st.session_state.setdefault("_session_facade_cache", {})
    if cache_key in cache:
        return cache[cache_key]

    result = (None, "Unknown load failure")
    if _find_offline_base(year, grand_prix, session_type=session_type) is not None:
        try:
            result = (SessionFacade(year, grand_prix, source="offline",
                                    session_type=session_type), None)
        except Exception as e:
            result = (None, str(e))
    else:
        import fastf1
        try:
            seswiver"]).cumsum() + 1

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
            pit_in_mask = stint_changed.shift(-1, fill_value=False) & (df["Driver"] == df["Driver"].shift(-1))
            df.loc[pit_in_mask, "PitInTime"] = df.loc[pit_in_mask, "Time"]

        return df
    except Exception as e:
        st.error(f"Parquet load error in load_laps: {e}")
        return None


@st.cache_data(show_spinner=False)
def load_results(year: int, grand_prix: str, session_type: str = "R"):
    """Return the pruned results DataFrame for the selected GP, or None."""
    base = _find_offline_base(year, grand_prix, session_type=session_type)
    if base is None:
        return None
    try:
        df = _read_parquet(os.path.join(SHOWCASE_DIR, f"{base}_results.parquet"), RESULTS_COLUMNS)
        for col in ("Q1", "Q2", "Q3"):
            if col in df.columns and not pd.api.types.is_timedelta64_dtype(df[col]):
                df[col] = pd.to_timedelta(pd.to_numeric(df[col], errors="coerce"), unit="s")
        return df
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_telemetry(year: int, grand_prix: str, session_type: str = "R"):
    """Return the pruned telemetry DataFrame for the selected GP, or None."""
    base = _find_offline_base(year, grand_prix, session_type=session_type)
    if base is None:
        return None
    path = os.path.join(SHOWCASE_DIR, f"{base}_telemetry.parquet")
    if not os.path.exists(path):
        return None
    try:
        return _read_parquet(path, TELEMETRY_COLUMNS)
    except Exception:
        return None


def _find_offline_base(year: int, grand_prix: str, session_type: str = "R"):
    """Resolve a GP name to a deterministic offline base slug (or None).

    Scans sorted(); numbered round files sort last and overwrite unnumbered
    duplicates, so 2026_15_azerbaijan_* is preferred over 2026_azerbaijan_*.

    session_type='R' matches only race files (2026_15_azerbaijan_laps.parquet);
    session_type='Q' matches only quali files (2026_15_azerbaijan_quali_laps.
    parquet). Quali files also end with '_laps.parquet', so the race scan
    must exclude the '_quali_' suffix explicitly to keep Race mode stable.
    """
    gp_clean = _ascii_fold(str(grand_prix).replace("Grand Prix", ""))
    canonical = _match_canonical(gp_clean)
    search_terms = {gp_clean}
    if canonical is not None:
        search_terms.update(GP_ALIASES[canonical])
        search_terms.add(canonical)

    if not os.path.exists(SHOWCASE_DIR):
        return None

    matched_base = None
    for f in sorted(os.listdir(SHOWCASE_DIR), key=_slug_sort_key):
        f_lower = f.lower()
        if not (f_lower.startswith(f"{year}_") and f_lower.endswith("_laps.parquet")):
            continue
        is_quali = "_quali_" in f_lower
        if session_type == "Q" and not is_quali:
            continue
        if session_type == "R" and is_quali:
            continue
        if any(term in f_lower for term in search_terms):
            matched_base = f.replace("_laps.parquet", "")
    return matched_base


# ---------------------------------------------------------------------------
# Session facade: offline MockSession + live FastF1 in one interface
# ---------------------------------------------------------------------------

class SessionFacade:
    """Uniform interface over offline Parquet data and live FastF1 sessions.

    Laps are always loaded; results and telemetry load lazily and are cached
    via module-level loaders, so unvisited tabs never pay for their data.
    """

    def __init__(self, year: int, grand_prix: str, source: str, live_session=None,
                 session_type: str = "R"):
        self.year = year
        self.grand_prix = grand_prix
        self.session_type = session_type
        self.source = source  # "offline" or "live"
        self._live = live_session
        if live_session is not None:
            self.laps = live_session.laps
        else:
            laps_df = load_laps(year, grand_prix, session_type=session_type)
            if laps_df is None:
                raise ValueError(
                    f"No offline Parquet data found for {year} {grand_prix} "
                    f"(session_type={session_type})"
                )
            from fastf1.core import Laps
            self.laps = Laps(laps_df)

    @property
    def results(self):
        if self._live is not None:
            return self._live.results
        if not hasattr(self, "_results"):
            res = load_results(self.year, self.grand_prix, session_type=self.session_type)
            self._results = res if res is not None else pd.DataFrame()
        return self._results

    @property
    def telemetry(self):
        if self._live is not None:
            return self._live.telemetry
        if not hasattr(self, "_telemetry"):
            tel = load_telemetry(self.year, self.grand_prix, session_type=self.session_type)
            self._telemetry = tel if tel is not None else pd.DataFrame()
        return self._telemetry

    @property
    def event(self):
        if self._live is not None:
            return self._live.event
        if not hasattr(self, "_event"):
            base = _find_offline_base(self.year, self.grand_prix, session_type=self.session_type)
            round_num = 1
            if base:
                for part in base.split("_"):
                    if part.isdigit() and int(part) != self.year:
                        round_num = int(part)
                        break
            self._event = {"RoundNumber": round_num}
        return self._event

    def get_round_number(self):
        """RoundNumber as int, safe for both dict events and FastF1 Event objects."""
        ev = self.event
        try:
            if hasattr(ev, "get"):  # plain dict (offline)
                return int(ev.get("RoundNumber", 1))
            return int(getattr(ev, "RoundNumber", 1))
        except (TypeError, ValueError):
            return 1

    def get_driver_telemetry(self, driver_abbr):
        """Best-effort telemetry for one driver (offline store or live session)."""
        if self._live is not None:
            try:
                return self._live.get_driver_telemetry(driver_abbr)
            except Exception:
                return None
        tel = self.telemetry
        if tel is None or tel.empty or "Driver" not in tel.columns:
            return None
        driver_data = tel[tel["Driver"] == str(driver_abbr)]
        if driver_data.empty:
            return None
        from fastf1.core import Telemetry
        return Telemetry(driver_data)

    @property
    def is_offline(self):
        return self._live is None


def load_session(year: int, grand_prix: str, session_type: str = "R") -> tuple:
    """Load the offline SessionFacade when Parquet data exists; otherwise fall
    back to the live FastF1 session. Returns (facade, error_message).

    session_type: 'R' (Race) or 'Q' (Qualifying). A GP whose Qualifying
    hasn't been exported yet still loads when a live FastF1 qualifying
    session is available; the returned (None, error) pair lets the app show
    a dedicated "no quali data" message instead of breaking the GP list.

    Deliberately NOT cached via st.cache_data: no session object (MockSession
    or FastF1) passes through the pickling cache. Offline builds are cheap
    because they only reference the individually cached pruned DataFrames, and
    the result is memoized in st.session_state so sidebar widget reruns don't
    rebuild it (live loads additionally reuse FastF1's own disk cache).
    """
    cache_key = (year, grand_prix, session_type)
    cache = st.session_state.setdefault("_session_facade_cache", {})
    if cache_key in cache:
        return cache[cache_key]

    result = (None, "Unknown load failure")
    if _find_offline_base(year, grand_prix, session_type=session_type) is not None:
        try:
            result = (SessionFacade(year, grand_prix, source="offline",
                                    session_type=session_type), None)
        except Exception as e:
            result = (None, str(e))
    else:
        import fastf1
        try:
            session = fastf1.get_session(year, grand_prix, session_type)
            session.load(telemetry=True, laps=True, weather=False)
            result = (SessionFacade(year, grand_prix, source="live",
                                    live_session=session, session_type=session_type), None)
        except Exception as e:
            result = (None, str(e))

    cache[cache_key] = result
    return result
