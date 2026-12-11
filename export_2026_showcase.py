import os
import time
import requests
import pandas as pd
import numpy as np
import fastf1

# Ensure local cache and output folders exist
os.makedirs("f1_cache", exist_ok=True)
os.makedirs("showcase_data", exist_ok=True)
fastf1.Cache.enable_cache("f1_cache")

YEAR = 2026
ROUND_NUM = 23
EVENT_QUERY = "Abu Dhabi"
SLUG = "abu_dhabi"

OPENF1_BASE = "https://api.openf1.org/v1"


def fetch_openf1(endpoint: str, params: dict, max_retries: int = 5) -> pd.DataFrame:
    """Fetch JSON from OpenF1 with exponential backoff for 429 rate limits."""
    url = f"{OPENF1_BASE}/{endpoint}"
    for attempt in range(max_retries):
        resp = requests.get(url, params=params, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            return pd.DataFrame(data) if data else pd.DataFrame()
        if resp.status_code == 429:
            wait = 2 ** (attempt + 1)
            print(f"  [OpenF1 429] Rate limited on {endpoint}, waiting {wait}s...")
            time.sleep(wait)
            continue
        resp.raise_for_status()
    return pd.DataFrame()


def sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Timedelta columns to float seconds so Parquet serializes cleanly."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_timedelta64_dtype(out[col]):
            out[col] = out[col].dt.total_seconds()
        elif pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].astype(str)
    return out


def export_via_fastf1(session_type: str) -> bool:
    """Try loading Race ('R') or Qualifying ('Q') via FastF1 and writing Parquet files."""
    prefix = f"{YEAR}_{ROUND_NUM:02d}_{SLUG}" if session_type == "R" else f"{YEAR}_{ROUND_NUM:02d}_{SLUG}_quali"
    print(f"\n--- Attempting FastF1 export for {EVENT_QUERY} ({session_type}) -> {prefix}_*.parquet ---")
    try:
        session = fastf1.get_session(YEAR, EVENT_QUERY, session_type)
        session.load(laps=True, telemetry=True, weather=False, messages=True)

        results_df = sanitize_for_parquet(session.results)
        laps_df = sanitize_for_parquet(session.laps)

        if results_df.empty or laps_df.empty:
            print("  FastF1 returned empty results/laps. Falling back to OpenF1...")
            return False

        # Build telemetry table (for Qualifying, only each driver's fastest lap is needed)
        telem_frames = []
        drivers = results_df["Abbreviation"].dropna().unique()
        for drv in drivers:
            drv_laps = session.laps.pick_drivers(drv)
            if drv_laps.empty:
                continue
            target_lap = drv_laps.pick_fastest()
            if target_lap is None or pd.isna(target_lap.get("LapTime")):
                continue
            try:
                tel = target_lap.get_telemetry().add_distance()
                tel["Driver"] = drv
                tel["LapNumber"] = int(target_lap["LapNumber"])
                keep_cols = [
                    c for c in ["Driver", "LapNumber", "Distance", "Speed", "Throttle", "Brake", "nGear", "RPM", "DRS", "X", "Y"]
                    if c in tel.columns
                ]
                telem_frames.append(sanitize_for_parquet(tel[keep_cols]))
            except Exception as e:
                print(f"  Skipping telemetry for {drv}: {e}")

        telem_df = pd.concat(telem_frames, ignore_index=True) if telem_frames else pd.DataFrame()

        results_df.to_parquet(f"showcase_data/{prefix}_results.parquet", index=False)
        laps_df.to_parquet(f"showcase_data/{prefix}_laps.parquet", index=False)
        if not telem_df.empty:
            telem_df.to_parquet(f"showcase_data/{prefix}_telemetry.parquet", index=False)

        print(f"  Saved {prefix}_results.parquet ({len(results_df)} rows)")
        print(f"  Saved {prefix}_laps.parquet ({len(laps_df)} rows)")
        print(f"  Saved {prefix}_telemetry.parquet ({len(telem_df)} rows)")
        return True
    except Exception as exc:
        print(f"  FastF1 failed ({exc}). Falling back to OpenF1...")
        return False


def export_via_openf1(session_type: str):
    """Fallback OpenF1 exporter for Abu Dhabi 2026 (Quali: Dec 5, Race: Dec 6)."""
    prefix = f"{YEAR}_{ROUND_NUM:02d}_{SLUG}" if session_type == "R" else f"{YEAR}_{ROUND_NUM:02d}_{SLUG}_quali"
    session_name = "Race" if session_type == "R" else "Qualifying"
    print(f"\n--- Exporting {EVENT_QUERY} ({session_name}) via OpenF1 fallback ---")

    sessions = fetch_openf1("sessions", {"year": YEAR, "country_name": "United Arab Emirates", "session_name": session_name})
    if sessions.empty:
        raise RuntimeError(f"Could not locate OpenF1 session_key for {YEAR} Abu Dhabi {session_name}")

    session_key = int(sessions.iloc[-1]["session_key"])
    print(f"  Found OpenF1 session_key={session_key}")

    drivers_df = fetch_openf1("drivers", {"session_key": session_key})
    laps_raw = fetch_openf1("laps", {"session_key": session_key})
    stints_raw = fetch_openf1("stints", {"session_key": session_key})
    pos_raw = fetch_openf1("position", {"session_key": session_key})

    # Map driver_number -> Abbreviation & TeamName
    drv_map = drivers_df.drop_duplicates("driver_number").set_index("driver_number")

    # Build normalized laps table
    laps_out = pd.DataFrame({
        "Driver": laps_raw["driver_number"].map(drv_map["name_acronym"]),
        "DriverNumber": laps_raw["driver_number"].astype(str),
        "Team": laps_raw["driver_number"].map(drv_map["team_name"]),
        "LapNumber": laps_raw["lap_number"],
        "LapTime": laps_raw["lap_duration"],
        "Sector1Time": laps_raw["duration_sector_1"],
        "Sector2Time": laps_raw["duration_sector_2"],
        "Sector3Time": laps_raw["duration_sector_3"],
        "SpeedST": laps_raw.get("st_speed", np.nan),
        "Compound": "UNKNOWN",
        "TyreLife": np.nan,
    })

    # Fetch Race Control messages to populate FastF1-compatible TrackStatus codes
    rc_raw = fetch_openf1("race_control", {"session_key": session_key})
    laps_out["TrackStatus"] = "1"
    if not rc_raw.empty and "lap_number" in rc_raw.columns:
        for _, rc in rc_raw.dropna(subset=["lap_number"]).iterrows():
            lap_n = int(rc["lap_number"])
            msg = str(rc.get("message", "")).upper()
            flag = str(rc.get("flag", "")).upper()
            cat = str(rc.get("category", "")).upper()

            if "VIRTUAL SAFETY CAR DEPLOYED" in msg or ("VSC" in msg and "DEPLOYED" in msg):
                laps_out.loc[laps_out["LapNumber"] >= lap_n, "TrackStatus"] = "6"
            elif "VIRTUAL SAFETY CAR ENDING" in msg or ("VSC" in msg and "ENDING" in msg):
                laps_out.loc[laps_out["LapNumber"] == lap_n, "TrackStatus"] = "7"
                laps_out.loc[laps_out["LapNumber"] > lap_n, "TrackStatus"] = "1"
            elif cat == "SAFETYCAR" and "DEPLOYED" in msg:
                laps_out.loc[laps_out["LapNumber"] >= lap_n, "TrackStatus"] = "4"
            elif cat == "SAFETYCAR" and ("IN THIS LAP" in msg or "ENDING" in msg):
                laps_out.loc[laps_out["LapNumber"] > lap_n, "TrackStatus"] = "1"
            elif flag == "RED" or "RED FLAG" in msg:
                laps_out.loc[laps_out["LapNumber"] == lap_n, "TrackStatus"] = "5"

    # Attach tire compound & life from stints
    if not stints_raw.empty:
        for _, st_row in stints_raw.iterrows():
            mask = (
                (laps_out["DriverNumber"] == str(st_row["driver_number"]))
                & (laps_out["LapNumber"] >= st_row["lap_start"])
                & (laps_out["LapNumber"] <= st_row["lap_end"])
            )
            laps_out.loc[mask, "Compound"] = st_row.get("compound", "UNKNOWN")
            laps_out.loc[mask, "TyreLife"] = (
                laps_out.loc[mask, "LapNumber"] - st_row["lap_start"] + st_row.get("tyre_age_at_start", 0) + 1
            )

    # Build classification results table
    latest_pos = (
        pos_raw.sort_values("date").groupby("driver_number").last()["position"]
        if not pos_raw.empty else pd.Series(dtype=float)
    )
    results_rows = []
    for drv_num, info in drv_map.iterrows():
        abbr = info.get("name_acronym", str(drv_num))
        drv_laps = laps_out[laps_out["DriverNumber"] == str(drv_num)]["LapTime"].dropna()
        best_lap = drv_laps.min() if not drv_laps.empty else np.nan
        results_rows.append({
            "DriverNumber": str(drv_num),
            "Abbreviation": abbr,
            "FullName": info.get("full_name", abbr),
            "TeamName": info.get("team_name", "Unknown"),
            "TeamColor": info.get("team_colour", "888888"),
            "Position": latest_pos.get(drv_num, np.nan),
            "GridPosition": np.nan,
            "Status": "Finished",
            "Points": 0.0,
            "Q1": best_lap if session_type == "Q" else np.nan,
            "Q2": best_lap if session_type == "Q" else np.nan,
            "Q3": best_lap if session_type == "Q" else np.nan,
        })
    results_out = pd.DataFrame(results_rows).sort_values("Position", na_position="last")

    # Fetch fastest-lap car telemetry & GPS coordinates per driver
    telem_frames = []
    for drv_num, info in drv_map.iterrows():
        abbr = info.get("name_acronym", str(drv_num))
        drv_raw = laps_raw[(laps_raw["driver_number"] == drv_num) & (laps_raw["lap_duration"].notna())]
        if drv_raw.empty:
            continue
        fastest = drv_raw.loc[drv_raw["lap_duration"].idxmin()]
        start_iso = fastest.get("date_start")
        dur = fastest.get("lap_duration")
        if pd.isna(start_iso) or pd.isna(dur):
            continue
        end_iso = (pd.to_datetime(start_iso, format="ISO8601") + pd.to_timedelta(float(dur), unit="s")).isoformat()
        car = fetch_openf1("car_data", {"session_key": session_key, "driver_number": drv_num, "date>": start_iso, "date<": end_iso})
        loc = fetch_openf1("location", {"session_key": session_key, "driver_number": drv_num, "date>": start_iso, "date<": end_iso})
        if car.empty:
            continue
        car["dt_parsed"] = pd.to_datetime(car["date"], format="ISO8601")
        car = car.sort_values("dt_parsed").reset_index(drop=True)
        dt = car["dt_parsed"].diff().dt.total_seconds().fillna(0)
        car["Distance"] = (car["speed"] / 3.6 * dt).cumsum()
        car["Driver"] = abbr
        car["LapNumber"] = int(fastest["lap_number"])
        car = car.rename(columns={"speed": "Speed", "throttle": "Throttle", "brake": "Brake", "n_gear": "nGear", "rpm": "RPM", "drs": "DRS"})
        if not loc.empty and len(loc) > 1:
            loc["dt_parsed"] = pd.to_datetime(loc["date"], format="ISO8601")
            loc = loc.sort_values("dt_parsed").reset_index(drop=True)
            car["X"] = np.interp(np.linspace(0, 1, len(car)), np.linspace(0, 1, len(loc)), loc["x"])
            car["Y"] = np.interp(np.linspace(0, 1, len(car)), np.linspace(0, 1, len(loc)), loc["y"])
        keep_cols = [c for c in ["Driver", "LapNumber", "Distance", "Speed", "Throttle", "Brake", "nGear", "RPM", "DRS", "X", "Y"] if c in car.columns]
        telem_frames.append(car[keep_cols])
        time.sleep(0.35)  # Respect OpenF1 rate limit

    telem_out = pd.concat(telem_frames, ignore_index=True) if telem_frames else pd.DataFrame()

    results_out.to_parquet(f"showcase_data/{prefix}_results.parquet", index=False)
    laps_out.to_parquet(f"showcase_data/{prefix}_laps.parquet", index=False)
    if not telem_out.empty:
        telem_out.to_parquet(f"showcase_data/{prefix}_telemetry.parquet", index=False)

    print(f"  [OpenF1] Saved {prefix}_results.parquet ({len(results_out)} rows)")
    print(f"  [OpenF1] Saved {prefix}_laps.parquet ({len(laps_out)} rows)")
    print(f"  [OpenF1] Saved {prefix}_telemetry.parquet ({len(telem_out)} rows)")


if __name__ == "__main__":
    for s_type in ("R", "Q"):
        export_via_openf1(s_type)
    print("\nDone! 2026 Abu Dhabi Grand Prix Race and Qualifying Parquet files are ready in showcase_data/.")