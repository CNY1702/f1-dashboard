"""Telemetry math helpers: unified lap+telemetry lookup, vectorized corner
detection, monotonic-safe delta-time computation, and time formatting."""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def fmt_lap_time(sec):
    """Format seconds as m:ss.mmm; returns 'N/A' for None/NaN."""
    if sec is None or pd.isna(sec):
        return "N/A"
    m = int(sec // 60)
    s = sec % 60
    return f"{m}:{s:06.3f}"


def lap_time_seconds(lap):
    """LapTime as seconds for a lap Series/row, or None for NaT/missing."""
    if lap is None:
        return None
    lt = lap.get("LapTime") if hasattr(lap, "get") else None
    if lt is None or pd.isna(lt):
        return None
    try:
        return lt.total_seconds()
    except AttributeError:
        return None


def lap_time_str(lap):
    """Short human label for a lap's time ('1:32.411'); '' when unavailable."""
    sec = lap_time_seconds(lap)
    if sec is None:
        return ""
    return fmt_lap_time(sec)


# ---------------------------------------------------------------------------
# Unified telemetry lookup
# ---------------------------------------------------------------------------

def get_telemetry_for_driver(session, driver_code, lap_mode="fastest", selected_lap_num=None):
    """Resolve (lap, telemetry) for a driver, in one place.

    Resolution order:
      1. Offline store (session.get_driver_telemetry): telemetry is a single
         push lap per driver, so the requested lap *record* is looked up in
         laps (respecting the 'Select by Lap Number' slider) purely for
         labels/times, and the offline telemetry is returned as-is.
      2. Live mode: the lap (fastest or by number) is found first, and
         telemetry comes from that lap via FastF1.

    Returns (lap, tel); (None, None) when nothing usable exists. Telemetry is
    always returned sorted by Distance with the monotonic-safe ordering the
    delta computation requires.
    """
    lap = _pick_lap(session, driver_code, lap_mode, selected_lap_num)

    tel = _get_offline_driver_telemetry(session, driver_code)
    if tel is not None:
        return lap, tel

    if lap is None:
        return None, None
    try:
        tel = lap.get_telemetry()
    except Exception:
        return lap, None
    return lap, _ensure_distance_sorted(tel)


def _pick_lap(session, driver_code, lap_mode="fastest", selected_lap_num=None):
    """Lap record for a driver: fastest, or by lap number, or None."""
    try:
        laps = session.laps.pick_driver(str(driver_code))
    except Exception:
        return None
    if laps is None or laps.empty:
        return None
    if lap_mode == "lap_number" and selected_lap_num is not None:
        match = laps[laps["LapNumber"] == selected_lap_num]
        if match.empty:
            return None
        return match.iloc[0]
    try:
        lap = laps.pick_fastest()
    except Exception:
        # pick_fastest() raises KeyError when optional ranking columns
        # (e.g. IsPersonalBest) are absent from the dataset; fall back to
        # the minimum valid LapTime.
        lap = None
    if lap is None or pd.isna(lap.get("LapTime", pd.NaT)):
        valid = laps.dropna(subset=["LapTime"])
        if valid.empty:
            return None
        lap = valid.loc[valid["LapTime"].idxmin()]
    return lap


def _get_offline_driver_telemetry(session, driver_code):
    """Offline telemetry slice for one driver, Distance-sorted, or None."""
    try:
        tel = session.get_driver_telemetry(driver_code)
    except Exception:
        return None
    if tel is None or tel.empty:
        return None
    if isinstance(tel, pd.DataFrame) and "Distance" in tel.columns:
        tel = tel.sort_values("Distance").reset_index(drop=True)
    return tel


def _ensure_distance_sorted(tel):
    if tel is None or tel.empty or "Distance" not in tel.columns:
        return tel
    return tel.sort_values("Distance").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Delta time (monotonic-safe)
# ---------------------------------------------------------------------------

def compute_delta_time(tel_1, tel_2, driver_labels=("", "")):
    """Delta (t1 - t2) resampled onto tel_1's distance grid.

    Falls back from FastF1's utils.delta_time to np.interp with monotonic
    Distance ordering enforced on both inputs, so telemetry dropouts can't
    silently produce garbage deltas. Returns (delta_series, distance_array)
    or (None, None) when interpolation isn't possible.
    """
    if tel_1 is None or tel_2 is None or tel_1.empty or tel_2.empty:
        return None, None
    for tel in (tel_1, tel_2):
        if "Distance" not in tel.columns or "Time" not in tel.columns:
            return None, None

    t1 = pd.to_timedelta(tel_1["Time"]).dt.total_seconds().values
    d1 = tel_1["Distance"].values
    t2 = pd.to_timedelta(tel_2["Time"]).dt.total_seconds().values
    d2 = tel_2["Distance"].values

    # Enforce strictly increasing distance so np.interp is well-defined.
    d1, t1 = _monotonic(d1, t1)
    d2, t2 = _monotonic(d2, t2)
    if len(d1) < 2 or len(d2) < 2:
        return None, None

    t2_resampled = np.interp(d1, d2, t2)
    return t1 - t2_resampled, d1


def _monotonic(dist, time):
    """Keep the first sample at each strictly increasing distance step."""
    dist = np.asarray(dist, dtype=float)
    time = np.asarray(time, dtype=float)
    if len(dist) == 0:
        return dist, time
    keep = np.concatenate(([True], np.diff(dist) > 1e-9))
    return dist[keep], time[keep]


# ---------------------------------------------------------------------------
# Vectorized corner detection
# ---------------------------------------------------------------------------

def detect_corners(tel_df, window=20, speed_cap=265.0, min_gap_m=130.0):
    """Detect corner apexes, braking initiation, and throttle pickup points.

    Vectorized with a NumPy sliding-window minimum (the loop-free equivalent
    of the original per-index scan). Requires Speed/Distance; handles missing
    Brake/Throttle columns and NaN values. Returns a list of corner dicts.
    """
    required = {"Speed", "Distance"}
    if tel_df is None or tel_df.empty or not required.issubset(tel_df.columns):
        return []

    speeds = pd.to_numeric(tel_df["Speed"], errors="coerce").values.astype(float)
    dists = pd.to_numeric(tel_df["Distance"], errors="coerce").values.astype(float)

    if "Brake" in tel_df.columns:
        raw_brakes = pd.to_numeric(tel_df["Brake"], errors="coerce").fillna(0).values.astype(float)
        is_binary_brake = np.nanmax(raw_brakes) <= 1.0 if len(raw_brakes) else True
        brake_threshold = 0.5 if is_binary_brake else 10.0
    else:
        raw_brakes = np.zeros_like(speeds)
        brake_threshold = 0.5
    if "Throttle" in tel_df.columns:
        throttles = pd.to_numeric(tel_df["Throttle"], errors="coerce").fillna(0).values.astype(float)
    else:
        throttles = np.zeros_like(speeds)

    valid = ~(np.isnan(speeds) | np.isnan(dists))
    if not valid.any():
        return []

    # Sliding-window local minimum: index i qualifies when speeds[i] is the
    # min of the window [i-w, i+w] (ties keep the first occurrence, matching
    # the original speeds[i] == min(...) semantics).
    w = int(window)
    if len(speeds) <= 2 * w:
        return []

    padded = np.full(len(speeds) + 2 * w, np.inf)
    padded[w:w + len(speeds)] = np.where(np.isnan(speeds), np.inf, speeds)
    win_min = np.lib.stride_tricks.sliding_window_view(padded, 2 * w + 1).min(axis=1)[:len(speeds)]

    is_min = speeds == win_min
    below_cap = np.nan_to_num(speeds, nan=np.inf) < speed_cap
    # Same interior range as the original loop: indices [w, len-w), which
    # also excludes spurious boundary minima at the start/end of the lap.
    interior = np.zeros(len(speeds), dtype=bool)
    interior[w:len(speeds) - w] = True
    candidate_idx = np.where(is_min & below_cap & valid & interior)[0]
    if len(candidate_idx) == 0:
        return []

    # Suppress duplicate apexes within min_gap_m of the previously kept one.
    kept = []
    last_kept_dist = -np.inf
    for i in candidate_idx:
        if dists[i] - last_kept_dist >= min_gap_m:
            kept.append(i)
            last_kept_dist = dists[i]
    if not kept:
        return []

    n = len(speeds)
    corners = []
    for i in kept:
        apex_dist = float(dists[i])
        apex_speed = float(speeds[i])

        # Braking initiation: scan back from the apex, tracking the furthest
        # sample at/above threshold, and stop at the first sample below half
        # threshold once braking has been seen (the original's early break,
        # which keeps the scan inside the braking zone adjacent to this apex).
        brake_dist = None
        for j in range(i, max(0, i - 150), -1):
            if raw_brakes[j] >= brake_threshold:
                brake_dist = dists[j]
            elif brake_dist is not None and raw_brakes[j] < (brake_threshold / 2):
                break
        if brake_dist is None:
            brake_dist = dists[max(0, i - 15)]

        # Throttle pickup: first sample at/above 90% within 150 samples ahead.
        hi = min(n, i + 150)
        seg_t = throttles[i:hi]
        full = np.where(seg_t >= 90)[0]
        if len(full):
            throttle_dist = float(dists[i + full[0]])
        else:
            throttle_dist = float(dists[min(n - 1, i + 15)])

        corners.append(
            {
                "apex_dist": apex_dist,
                "apex_speed": apex_speed,
                "brake_dist": brake_dist,
                "throttle_dist": throttle_dist,
            }
        )
    return corners


def match_corners_for_comparison(corners_1, corners_2, max_match_dist=120.0, max_turns=22):
    """Pair corners from two drivers by apex distance (nearest within window)."""
    records = []
    for idx, c1 in enumerate(corners_1[:max_turns]):
        candidates = [c for c in corners_2 if abs(c["apex_dist"] - c1["apex_dist"]) < max_match_dist]
        if not candidates:
            continue
        c2 = min(candidates, key=lambda c: abs(c["apex_dist"] - c1["apex_dist"]))
        records.append((idx, c1, c2))
    return records
