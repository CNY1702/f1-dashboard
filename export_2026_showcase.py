import os
import re
import time
import requests
import pandas as pd
import numpy as np

SHOWCASE_DIR = "showcase_data"
os.makedirs(SHOWCASE_DIR, exist_ok=True)

YEAR = 2026
OPENF1_BASE = "https://api.openf1.org/v1"


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def fetch_openf1(endpoint: str, params: dict, max_retries: int = 5) -> pd.DataFrame:
    """Fetch JSON from OpenF1 with exponential backoff for 429 rate limits and safe 404 handling."""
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
        if resp.status_code == 404:
            print(f"  [OpenF1 404] No data available for {endpoint} ({params}), skipping.")
            return pd.DataFrame()
        resp.raise_for_status()
    return pd.DataFrame()


def export_session(session_key: int, round_num: int, slug: str, session_type: str):
    """Export one 2026 Race ('R') or Qualifying ('Q') session into showcase_data/."""
    prefix = (
        f"{YEAR}_{round_num:02d}_{slug}"
        if session_type == "R"
        else f"{YEAR}_{round_num:02d}_{slug}_quali"
    )
    results_path = os.path.join(SHOWCASE_DIR, f"{prefix}_results.parquet")
    laps_path = os.path.join(SHOWCASE_DIR, f"{prefix}_laps.parquet")
    telem_path = os.path.join(SHOWCASE_DIR, f"{prefix}_telemetry.parquet")

    if os.path.exists(results_path) and os.path.exists(laps_path) and os.path.exists(telem_path):
        print(f"  Skipping {prefix} (already exported)")
        return

    session_name = "Race" if session_type == "R" else "Qualifying"
    print(f"\n--- Exporting {prefix} ({session_name}, session_key={session_key}) ---")

    drivers_df = fetch_openf1("drivers", {"session_key": session_key})
    laps_raw = fetch_openf1("laps", {"session_key": session_key})
    stints_raw = fetch_openf1("stints", {"session_key": session_key})
    pos_raw = fetch_openf1("position", {"session_key": session_key})
    rc_raw = fetch_openf1("race_control", {"session_key": session_key})

    if drivers_df.empty or laps_raw.empty:
        print(f"  No completed data yet for {prefix}, skipping.")
        return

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
        "Stint": np.nan,
        "TrackStatus": "1",
    })

    # Map Race Control messages to FastF1-compatible TrackStatus codes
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

    # Attach tire compound, stint, & life from stints
    if not stints_raw.empty:
        for _, st_row in stints_raw.iterrows():
            mask = (
                (laps_out["DriverNumber"] == str(st_row["driver_number"]))
                & (laps_out["LapNumber"] >= st_row["lap_start"])
                & (laps_out["LapNumber"] <= st_row["lap_end"])
            )
            laps_out.loc[mask, "Compound"] = st_row.get("compound", "UNKNOWN")
            laps_out.loc[mask, "Stint"] = st_row.get("stint_number", np.nan)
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
        time.sleep(0.35)

    telem_out = pd.concat(telem_frames, ignore_index=True) if telem_frames else pd.DataFrame()

    results_out.to_parquet(results_path, index=False)
    laps_out.to_parquet(laps_path, index=False)
    if not telem_out.empty:
        telem_out.to_parquet(telem_path, index=False)

    print(f"  [OpenF1] Saved {prefix} (results={len(results_out)}, laps={len(laps_out)}, telem={len(telem_out)})")


def main():
    sessions = fetch_openf1("sessions", {"year": YEAR})
    if sessions.empty:
        print(f"No OpenF1 sessions found for {YEAR}.")
        return

    now_utc = pd.Timestamp.now(tz="UTC")
    sessions["date_end_dt"] = pd.to_datetime(sessions["date_end"], format="ISO8601", utc=True, errors="coerce")
    completed = sessions[
        sessions["session_name"].isin(["Race", "Qualifying"])
        & (sessions["date_end_dt"] < now_utc)
    ].sort_values("date_start")

    if completed.empty:
        print(f"No completed Race/Qualifying sessions found for {YEAR}.")
        return

    current_round = 0
    seen_meetings = {}

    for _, row in completed.iterrows():
        mk = row["meeting_key"]
        if mk not in seen_meetings:
            check_laps = fetch_openf1("laps", {"session_key": int(row["session_key"])})
            if check_laps.empty:
                continue
            current_round += 1
            seen_meetings[mk] = current_round

        round_num = seen_meetings[mk]
        slug = slugify(row.get("country_name", row.get("location", f"round_{round_num}")))
        s_type = "R" if row["session_name"] == "Race" else "Q"
        try:
            export_session(int(row["session_key"]), round_num, slug, s_type)
        except Exception as exc:
            print(f"  [Error] Skipping {round_num:02d}_{slug} ({s_type}): {exc}")

    print("\nDone! All completed 2026 Race and Qualifying Parquet files are synced in showcase_data/.")


if __name__ == "__main__":
    main()
