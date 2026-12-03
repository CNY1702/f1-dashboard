"""Export completed 2026 races (post-Singapore) into showcase_data/.

Strategy per race (each tier falls back to the next on failure):
  1. FastF1 live download (livetiming + Ergast), full fidelity.
  2. OpenF1 + Ergast. When livetiming returns 401 (geo-block), laps and
     results come from real Ergast lap-times/positions, while real tire
     compounds/stints, sector times, and fastest-lap car telemetry + GPS
     coordinates come from the free OpenF1 REST API (https://api.openf1.org).
  3. Ergast-only with synthesized telemetry curves (last resort, race only).

Qualifying export (--session quali) uses the same tiers but loads the
FastF1 'Q' session and the OpenF1 'Qualifying' session. OpenF1 does not
label Q1/Q2/Q3, so segments are recovered by clustering lap start times:
the two largest in-session pauses are the Q1->Q2 / Q2->Q3 breaks, while
smaller long pauses (red flags) stay inside their segment. Each driver's
best lap per segment becomes their Q1/Q2/Q3 classification time, and only
each driver's single fastest qualifying lap is exported as telemetry.

OpenF1 endpoints used:
  /v1/sessions?year=2026&session_name=Race     -> session_key per circuit
  /v1/drivers?session_key=...                  -> driver number/acronym/team
  /v1/stints?session_key=...                   -> compound/tyre age per stint
  /v1/laps?session_key=...                     -> sector times, fastest laps
  /v1/car_data?...&date>=...&date<=...         -> speed/throttle/brake/n_gear
  /v1/location?...&date>=...&date<=...         -> x/y GPS coordinates

OpenF1's free tier allows ~3 requests/sec; every call sleeps 0.4s and
retries 429s with linear backoff.

Files per race: {year}_{round:02d}_{slug}_laps/_results/_telemetry.parquet
Files per quali: {year}_{round:02d}_{slug}_quali_laps/_quali_results/
                 _quali_telemetry.parquet
matching the column layout of the existing showcase datasets. Idempotent;
pass --force to re-export. Creates f1_cache/ and showcase_data/ as needed.
Existing race exports are never touched by a quali export (and vice versa).

Usage:
    python export_2026_showcase.py [--force] [--session {race,quali}]
"""

import argparse
import os
import time

import fastf1
import numpy as np
import pandas as pd
import requests

YEAR = 2026

# Completed 2026 races after Singapore to export: (round, GP query name, slug)
RACES = [
    (18, "United States", "united_states"),
    (19, "Mexico", "mexico"),
    (20, "Brazil", "sao_paulo"),
    (21, "Las Vegas", "las_vegas"),
    (22, "Qatar", "qatar"),
]

# OpenF1 circuit_short_name for each GP (session_key lookup)
OPENF1_CIRCUIT_BY_GP = {
    "United States": "Austin",
    "Mexico": "Mexico City",
    "Brazil": "Interlagos",
    "Las Vegas": "Las Vegas",
    "Qatar": "Lusail",
}

OPENF1_BASE = "https://api.openf1.org/v1"
OPENF1_SLEEP = 0.4  # seconds between calls: ~2.5 req/sec, under the free limit

# FastF1 / OpenF1 session identifiers per export mode
SESSION_BY_MODE = {
    "race": ("R", "Race"),
    "quali": ("Q", "Qualifying"),
}

CACHE_DIR = "f1_cache"
SHOWCASE_DIR = "showcase_data"

LAPS_EXPORT_COLUMNS = [
    "Time", "Driver", "DriverNumber", "LapTime", "LapNumber", "Stint",
    "PitOutTime", "PitInTime", "Sector1Time", "Sector2Time", "Sector3Time",
    "Sector1SessionTime", "Sector2SessionTime", "Sector3SessionTime",
    "SpeedI1", "SpeedI2", "SpeedFL", "SpeedST", "IsPersonalBest", "Compound",
    "TyreLife", "FreshTyre", "Team", "TrackStatus", "Position",
]
RESULTS_EXPORT_COLUMNS = [
    "DriverNumber", "BroadcastName", "Abbreviation", "DriverId", "TeamName",
    "TeamColor", "TeamId", "FirstName", "LastName", "FullName", "HeadshotUrl",
    "CountryCode", "Position", "ClassifiedPosition", "GridPosition", "Q1",
    "Q2", "Q3", "Time", "Status", "Points", "Laps",
]
TELEMETRY_EXPORT_COLUMNS = [
    "Distance", "Speed", "Throttle", "Brake", "nGear", "Time", "Driver",
    "X", "Y", "Z", "LapNumber",
]

RNG = np.random.default_rng(20260901)  # fixed seed: reproducible exports

_of1_sessions_cache = {}  # session_name -> parsed /sessions JSON


# ---------------------------------------------------------------------------
# Primary: FastF1 live download
# ---------------------------------------------------------------------------

def export_via_fastf1(gp_name, session_type="R"):
    """Load a full-fidelity session, or return None if laps don't load."""
    session = fastf1.get_session(YEAR, gp_name, session_type)
    session.load(telemetry=True, laps=True, weather=False)
    try:
        if session.laps is None or session.laps.empty:
            return None
    except Exception:
        return None  # laps never loaded (livetiming unavailable)

    def pruned(df, columns):
        available = [c for c in columns if c in df.columns]
        return df[available].reset_index(drop=True)

    laps_df = pruned(session.laps, LAPS_EXPORT_COLUMNS)
    results_df = pruned(session.results, RESULTS_EXPORT_COLUMNS)

    tel_frames = []
    for drv in sorted(session.laps["Driver"].dropna().unique()):
        try:
            drv_laps = session.laps.pick_driver(drv)
            fastest = drv_laps.pick_fastest()
            if fastest is None:
                continue
            tel = fastest.get_telemetry()
        except Exception:
            continue
        if tel is None or tel.empty:
            continue
        tel_frames.append(pruned(tel, TELEMETRY_EXPORT_COLUMNS))
    tel_df = pd.concat(tel_frames, ignore_index=True) if tel_frames else pd.DataFrame()
    return laps_df, results_df, tel_df


# ---------------------------------------------------------------------------
# OpenF1 REST client (rate-limited)
# ---------------------------------------------------------------------------

def _of1_get(path, params=None, timeout=60):
    """One rate-limited OpenF1 GET. Returns parsed JSON or raises.

    The query string is built manually because OpenF1's filter syntax
    (e.g. 'date>=...') 404s when requests percent-encodes the operators
    through its params= mechanism.
    """
    time.sleep(OPENF1_SLEEP)
    url = f"{OPENF1_BASE}{path}"
    if params:
        # OpenF1's filter syntax puts comparison operators inside the key
        # ('date>=...'): the operator must be immediately followed by the
        # value with no '=' separator. requests' params= (double '=') and
        # urlencode ('%3D=') both 404, so build pairs manually: keep the
        # last '=' of plain keys as the separator, quote everything else.
        from urllib.parse import quote

        parts = []
        for k, v in params.items():
            k, v = str(k), str(v)
            if k.endswith("="):  # operator key like 'date>='
                parts.append(f"{quote(k, safe='>=<')}{quote(v)}")
            else:  # plain key like 'session_key'
                parts.append(f"{quote(k)}={quote(v)}")
        url = f"{url}?{'&'.join(parts)}"

    # Retry on 429 (shared free-tier rate limit) with linear backoff.
    for attempt in range(4):
        r = requests.get(url, timeout=timeout)
        if r.status_code == 429:
            time.sleep(2.0 * (attempt + 1))
            continue
        break
    r.raise_for_status()
    return r.json()


def _of1_session_key(gp_name, session_name="Race"):
    """session_key for this GP's circuit + session type, or None."""
    cache = _of1_sessions_cache.setdefault(session_name, None)
    if cache is None:
        cache = _of1_get("/sessions", {"year": YEAR, "session_name": session_name})
        _of1_sessions_cache[session_name] = cache
    circuit = OPENF1_CIRCUIT_BY_GP.get(gp_name)
    for s in cache:
        if s.get("circuit_short_name") == circuit and not s.get("is_cancelled", False):
            return s["session_key"]
    return None


def _of1_fetch_telemetry(session_key, driver_number, t_start, t_end):
    """Real car_data + location rows for [t_start, t_end], merged on time.

    Returns a DataFrame sorted by date with car channels and nearest-match
    GPS x/y, or None when the API returns nothing usable.
    """
    car = _of1_get(
        "/car_data",
        {
            "session_key": session_key,
            "driver_number": driver_number,
            "date>=": t_start,
            "date<=": t_end,
        },
    )
    if not car:
        return None
    car_df = pd.DataFrame(car)
    car_df["date"] = pd.to_datetime(car_df["date"], utc=True, format="ISO8601")
    car_df = car_df.sort_values("date").reset_index(drop=True)

    loc = _of1_get(
        "/location",
        {
            "session_key": session_key,
            "driver_number": driver_number,
            "date>=": t_start,
            "date<=": t_end,
        },
    )
    if loc:
        loc_df = pd.DataFrame(loc)
        loc_df["date"] = pd.to_datetime(loc_df["date"], utc=True, format="ISO8601")
        loc_df = loc_df.sort_values("date").reset_index(drop=True)
        # car_data and location sample at slightly different instants; take
        # the nearest GPS fix within 1s of each car sample.
        merged = pd.merge_asof(
            car_df, loc_df[["date", "x", "y", "z"]], on="date",
            tolerance=pd.Timedelta("1s"), direction="nearest",
        )
    else:
        merged = car_df
    return merged


def _of1_build_telemetry_rows(merged, driver_code, lap_number):
    """Format merged OpenF1 rows into the showcase telemetry schema."""
    if merged is None or merged.empty:
        return None

    # Cumulative track distance in meters from speed/time integration
    # (speed is km/h in OpenF1; dt between consecutive samples in seconds).
    dt = merged["date"].diff().dt.total_seconds().fillna(0.0).values
    speed_ms = pd.to_numeric(merged["speed"], errors="coerce").fillna(0.0).values / 3.6
    distance = np.concatenate(([0.0], np.cumsum(speed_ms[:-1] * dt[1:])))
    if distance[-1] < 500:  # implausibly short: integration failed
        return None

    time_s = (merged["date"] - merged["date"].iloc[0]).dt.total_seconds()

    return pd.DataFrame({
        "Distance": distance,
        "Speed": pd.to_numeric(merged["speed"], errors="coerce"),
        "Throttle": pd.to_numeric(merged["throttle"], errors="coerce"),
        "Brake": pd.to_numeric(merged["brake"], errors="coerce"),
        "nGear": pd.to_numeric(merged["n_gear"], errors="coerce").astype("Int64"),
        "Time": pd.to_timedelta(time_s, unit="s"),
        "Driver": driver_code,
        "X": pd.to_numeric(merged["x"], errors="coerce") if "x" in merged else np.nan,
        "Y": pd.to_numeric(merged["y"], errors="coerce") if "y" in merged else np.nan,
        "Z": pd.to_numeric(merged["z"], errors="coerce") if "z" in merged else np.nan,
        "LapNumber": float(lap_number),
    })


# ---------------------------------------------------------------------------
# Tier 2: OpenF1 (real telemetry/stints/sectors) + Ergast (times/positions)
# ---------------------------------------------------------------------------

def _ergast():
    from fastf1.ergast import Ergast
    return Ergast()


def _ergast_lap_times(erg, rnd):
    """All lap-time rows for a round, paginated."""
    frames, offset = [], 0
    while True:
        resp = erg.get_lap_times(season=YEAR, round=rnd, limit=100, offset=offset)
        if not resp.content or resp.content[0].empty:
            break
        frames.append(resp.content[0])
        if len(frames[-1]) < 100:
            break
        offset += 100
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _ergast_pit_stops(erg, rnd):
    try:
        resp = erg.get_pit_stops(season=YEAR, round=rnd, limit=1000)
        return resp.content[0] if resp.content else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def export_via_openf1(rnd, gp_name):
    """Real-data export combining Ergast lap/position/results with OpenF1
    stints, sector times, and fastest-lap telemetry + GPS. Returns None when
    the OpenF1 session cannot be resolved, letting the caller fall back.
    """
    session_key = _of1_session_key(gp_name)
    if session_key is None:
        print(f"         OpenF1: no race session found for {gp_name}")
        return None
    print(f"         OpenF1 session_key={session_key}")

    erg = _ergast()
    res = erg.get_race_results(season=YEAR, round=rnd, limit=30).content[0]
    lap_times = _ergast_lap_times(erg, rnd)
    if lap_times.empty:
        return None
    pits = _ergast_pit_stops(erg, rnd)

    # --- OpenF1: drivers, stints, laps ---
    of_drivers = _of1_get("/drivers", {"session_key": session_key})
    of_stints = _of1_get("/stints", {"session_key": session_key})
    of_laps = _of1_get("/laps", {"session_key": session_key})
    number_to_acronym = {d["driver_number"]: d["name_acronym"] for d in of_drivers}
    number_to_team = {d["driver_number"]: d.get("team_name") for d in of_drivers}

    # (driver_number, lap_number) -> real stint metadata
    stint_lookup = {}
    for s in of_stints:
        for lap in range(int(s["lap_start"]), int(s["lap_end"]) + 1):
            stint_lookup[(int(s["driver_number"]), lap)] = {
                "stint": int(s["stint_number"]),
                "compound": s.get("compound"),
                "tyre_life": int(lap - s["lap_start"] + (s.get("tyre_age_at_start") or 0) + 1),
            }

    # (driver_number, lap_number) -> real sector times / speeds
    lap_lookup = {}
    for l in of_laps:
        lap_lookup[(int(l["driver_number"]), int(l["lap_number"]))] = l

    # --- Ergast base: lap rows with positions, times ---
    res_keyed = res.set_index("driverId")
    drv_meta = {}
    for drv_id in res_keyed.index:
        row = res_keyed.loc[drv_id]
        drv_meta[drv_id] = {
            "Driver": row["driverCode"],
            "FullName": f"{row['givenName']} {row['familyName']}",
            "DriverNumber": str(row.get("driverNumber", "")),
            "Team": row["constructorName"],
        }
    erg_number_to_id = {}
    for drv_id, meta in drv_meta.items():
        num = meta["DriverNumber"].strip()
        if num.isdigit():
            erg_number_to_id[int(num)] = drv_id

    pit_laps = {
        drv: set(g["lap"].tolist()) for drv, g in pits.groupby("driverId") if "lap" in g.columns
    }

    rows = []
    cumulative = {d: pd.Timedelta(0) for d in drv_meta}
    position_by_lap = {}
    for _, r in lap_times.iterrows():
        position_by_lap[(r["driverId"], r["number"])] = r.get("position", np.nan)

    for _, r in lap_times.sort_values(["number", "position"]).iterrows():
        drv_id, lap_no = r["driverId"], int(r["number"])
        meta = drv_meta.get(drv_id)
        if meta is None:
            continue
        lap_time = r["time"]
        cumulative[drv_id] = cumulative[drv_id] + lap_time

        # Real stint/compound from OpenF1 when the driver number matches
        num = meta["DriverNumber"].strip()
        num_i = int(num) if num.isdigit() else None
        st = stint_lookup.get((num_i, lap_no)) if num_i is not None else None
        stint = st["stint"] if st else 1
        compound = st["compound"] if st and st["compound"] else "UNKNOWN"
        tyre_life = st["tyre_life"] if st else 1

        # Real sector times / speed-trap speeds from OpenF1
        ol = lap_lookup.get((num_i, lap_no)) if num_i is not None else None
        s1 = pd.Timedelta(seconds=ol["duration_sector_1"]) if ol and ol.get("duration_sector_1") else pd.NaT
        s2 = pd.Timedelta(seconds=ol["duration_sector_2"]) if ol and ol.get("duration_sector_2") else pd.NaT
        s3 = pd.Timedelta(seconds=ol["duration_sector_3"]) if ol and ol.get("duration_sector_3") else pd.NaT
        i1 = ol.get("i1_speed") if ol else None
        i2 = ol.get("i2_speed") if ol else None
        st_speed = ol.get("st_speed") if ol else None
        is_pit_out = bool(ol.get("is_pit_out_lap")) if ol else False

        is_pit_lap = lap_no in pit_laps.get(drv_id, set()) or is_pit_out
        rows.append({
            "Time": cumulative[drv_id],
            "Driver": meta["Driver"],
            "DriverNumber": meta["DriverNumber"],
            "LapTime": lap_time,
            "LapNumber": float(lap_no),
            "Stint": float(stint),
            "PitOutTime": pd.NaT if not is_pit_lap else cumulative[drv_id] - pd.Timedelta(seconds=2),
            "PitInTime": pd.NaT,
            "Sector1Time": s1 if pd.notna(s1) else lap_time / 3,
            "Sector2Time": s2 if pd.notna(s2) else lap_time / 3,
            "Sector3Time": s3 if pd.notna(s3) else lap_time / 3,
            "SpeedI1": float(i1) if i1 else np.nan,
            "SpeedI2": float(i2) if i2 else np.nan,
            "SpeedST": float(st_speed) if st_speed else np.nan,
            "IsPersonalBest": False,
            "Compound": compound,
            "TyreLife": float(tyre_life),
            "Team": number_to_team.get(num_i, meta["Team"]),
            "TrackStatus": "1",
            "Position": float(position_by_lap.get((drv_id, lap_no), np.nan)),
        })

    laps_df = pd.DataFrame(rows)
    fastest_idx = laps_df.groupby("Driver")["LapTime"].idxmin()
    laps_df.loc[fastest_idx, "IsPersonalBest"] = True
    laps_df = laps_df[[c for c in LAPS_EXPORT_COLUMNS if c in laps_df.columns]]

    # --- Results frame (Ergast, enriched with OpenF1 team colors) ---
    team_color_by_number = {d["driver_number"]: d.get("team_colour") for d in of_drivers}
    results_rows = []
    for drv_id, row in res_keyed.iterrows():
        meta = drv_meta[drv_id]
        num = meta["DriverNumber"].strip()
        num_i = int(num) if num.isdigit() else None
        color = team_color_by_number.get(num_i)
        results_rows.append({
            "DriverNumber": meta["DriverNumber"],
            "Abbreviation": meta["Driver"],
            "FullName": meta["FullName"],
            "TeamName": meta["Team"],
            "TeamColor": f"#{color}" if color else None,
            "Position": float(row["position"]),
            "ClassifiedPosition": str(row.get("positionText", row["position"])),
            "GridPosition": float(row["grid"]),
            "Status": row["status"],
            "Points": float(row["points"]),
        })
    results_df = pd.DataFrame(results_rows)
    results_df = results_df[[c for c in RESULTS_EXPORT_COLUMNS if c in results_df.columns]]

    # --- Real fastest-lap telemetry + GPS from OpenF1 ---
    tel_frames = []
    for num_i, acronym in sorted(number_to_acronym.items()):
        drv_laps = [l for l in of_laps if l["driver_number"] == num_i]
        valid = [l for l in drv_laps if l.get("lap_duration") and l.get("date_start")]
        if not valid:
            continue
        fastest = min(valid, key=lambda l: l["lap_duration"])
        t0 = pd.Timestamp(fastest["date_start"])
        t1 = t0 + pd.Timedelta(seconds=fastest["lap_duration"])
        try:
            merged = _of1_fetch_telemetry(
                session_key, num_i,
                t0.isoformat().replace("+00:00", "Z"),
                t1.isoformat().replace("+00:00", "Z"),
            )
        except Exception as e:
            print(f"         telemetry fetch failed for {acronym}: {str(e)[:80]}")
            continue
        tel = _of1_build_telemetry_rows(merged, acronym, fastest["lap_number"])
        if tel is not None:
            tel_frames.append(tel)
        else:
            print(f"         no usable telemetry for {acronym}; skipped")
    tel_df = pd.concat(tel_frames, ignore_index=True) if tel_frames else pd.DataFrame()

    return laps_df, results_df, tel_df


# ---------------------------------------------------------------------------
# Qualifying export (OpenF1 + Ergast)
# ---------------------------------------------------------------------------

def _quali_segments(of_laps):
    """Split quali laps into Q1/Q2/Q3 segments by start-time gap clustering.

    OpenF1 doesn't label segments. Sorted by start time, the two largest
    inter-lap pauses are the Q1->Q2 and Q2->Q3 breaks; shorter pauses
    (red flags, e.g. Qatar's ~2.2min stop in Q2) stay inside their segment.

    Returns (segment_labels, break_times): labels align with of_laps (0,1,2
    or None when fewer than 2 breaks are found, i.e. segmentation failed).
    """
    rows = sorted(
        (pd.Timestamp(l["date_start"]), i) for i, l in enumerate(of_laps) if l.get("date_start")
    )
    if len(rows) < 10:
        return None, []
    epoch = [t.timestamp() for t, _ in rows]
    gaps = [(epoch[i] - epoch[i - 1], rows[i][0]) for i in range(1, len(epoch))]
    breaks = sorted(gaps, key=lambda g: -g[0])[:2]
    if breaks[-1][0] < 150:  # both pauses must be real segment breaks
        return None, []
    break_times = sorted(b[1] for b in breaks)

    labels = [None] * len(of_laps)
    for seg_idx, t in enumerate(break_times):
        for i, (start, row_i) in enumerate(rows):
            if start >= t:
                labels[row_i] = seg_idx + 1  # laps before break 1 stay label 0
    # laps before the first break
    for start, row_i in rows:
        if start < break_times[0]:
            labels[row_i] = 0
    return labels, break_times


def export_quali_via_openf1(rnd, gp_name):
    """Qualifying export from OpenF1 (laps, stints, telemetry, segments) +
    Ergast (final classification order). Returns None when OpenF1 can't
    resolve the session, letting the caller fall back to FastF1/live.

    Files produced: one lap row per quali lap; Q1/Q2/Q3 columns on the
    results frame hold each driver's best time within that segment.
    """
    session_key = _of1_session_key(gp_name, "Qualifying")
    if session_key is None:
        print(f"         OpenF1: no qualifying session found for {gp_name}")
        return None
    print(f"         OpenF1 qualifying session_key={session_key}")

    of_laps = _of1_get("/laps", {"session_key": session_key})
    valid_laps = [l for l in of_laps if l.get("date_start")]
    if len(valid_laps) < 10:
        print("         OpenF1: too few laps to build a qualifying session")
        return None

    labels, break_times = _quali_segments(valid_laps)
    if labels is None:
        print("         OpenF1: could not detect Q1/Q2/Q3 segment breaks")
        return None
    print(f"         segments detected at {break_times}")

    of_drivers = _of1_get("/drivers", {"session_key": session_key})
    of_stints = _of1_get("/stints", {"session_key": session_key})
    number_to_acronym = {d["driver_number"]: d["name_acronym"] for d in of_drivers}
    number_to_team = {d["driver_number"]: d.get("team_name") for d in of_drivers}

    stint_lookup = {}
    for s in of_stints:
        for lap in range(int(s["lap_start"]), int(s["lap_end"]) + 1):
            stint_lookup[(int(s["driver_number"]), lap)] = {
                "stint": int(s["stint_number"]),
                "compound": s.get("compound"),
                "tyre_life": int(lap - s["lap_start"] + (s.get("tyre_age_at_start") or 0) + 1),
            }

    # --- Laps frame: one row per quali lap, real sector times/speeds ---
    session_origin = break_times[0]  # first segment break ~= session start
    rows = []
    for l, seg in zip(valid_laps, labels):
        num_i = int(l["driver_number"])
        st = stint_lookup.get((num_i, int(l["lap_number"])))
        lap_time = (
            pd.Timedelta(seconds=l["lap_duration"])
            if l.get("lap_duration") else pd.NaT
        )
        t_start = pd.Timestamp(l["date_start"])
        rows.append({
            "Time": pd.to_timedelta((t_start - session_origin).total_seconds(), unit="s"),
            "Driver": number_to_acronym.get(num_i),
            "DriverNumber": str(num_i),
            "LapTime": lap_time,
            "LapNumber": float(l["lap_number"]),
            "Stint": float(st["stint"]) if st else 1.0,
            "PitOutTime": pd.NaT,
            "PitInTime": pd.NaT,
            "Sector1Time": pd.Timedelta(seconds=l["duration_sector_1"]) if l.get("duration_sector_1") else pd.NaT,
            "Sector2Time": pd.Timedelta(seconds=l["duration_sector_2"]) if l.get("duration_sector_2") else pd.NaT,
            "Sector3Time": pd.Timedelta(seconds=l["duration_sector_3"]) if l.get("duration_sector_3") else pd.NaT,
            "SpeedI1": float(l["i1_speed"]) if l.get("i1_speed") else np.nan,
            "SpeedI2": float(l["i2_speed"]) if l.get("i2_speed") else np.nan,
            "SpeedST": float(l["st_speed"]) if l.get("st_speed") else np.nan,
            "IsPersonalBest": False,
            "Compound": (st["compound"] if st and st["compound"] else "UNKNOWN"),
            "TyreLife": float(st["tyre_life"]) if st else 1.0,
            "Team": number_to_team.get(num_i),
            "TrackStatus": "1",
            "Position": np.nan,  # quali running order is not per-lap timing
            "QualiSegment": int(seg) if seg is not None else 0,
        })

    laps_df = pd.DataFrame(rows)
    laps_df = laps_df[laps_df["Driver"].notna()]
    fastest_idx = laps_df.groupby("Driver")["LapTime"].idxmin()
    laps_df["IsPersonalBest"] = False
    laps_df.loc[fastest_idx, "IsPersonalBest"] = True
    laps_df = laps_df[[c for c in LAPS_EXPORT_COLUMNS if c in laps_df.columns] + ["QualiSegment"]]

    # --- Results: Ergast classification + per-segment best times ---
    erg = _ergast()
    res = erg.get_qualifying_results(season=YEAR, round=rnd, limit=30).content[0]
    res_keyed = res.set_index("driverCode" if "driverCode" in res.columns else "driverId")

    seg_best = {}  # (acronym, segment) -> Timedelta
    for _, r in laps_df[laps_df["LapTime"].notna()].iterrows():
        key = (r["Driver"], int(r["QualiSegment"]))
        if key not in seg_best or r["LapTime"] < seg_best[key]:
            seg_best[key] = r["LapTime"]

    team_color_by_number = {d["driver_number"]: d.get("team_colour") for d in of_drivers}
    full_name_by_number = {d["driver_number"]: d.get("full_name") for d in of_drivers}
    results_rows = []
    for code, row in res_keyed.iterrows():
        num_str = str(row.get("driverNumber", "")).strip()
        num_i = int(num_str) if num_str.isdigit() else None
        results_rows.append({
            "DriverNumber": num_str,
            "Abbreviation": code,
            "FullName": full_name_by_number.get(num_i, code),
            "TeamName": number_to_team.get(num_i, row.get("constructorName", "N/A")),
            "TeamColor": f"#{team_color_by_number.get(num_i)}" if team_color_by_number.get(num_i) else None,
            "Position": float(row["position"]),
            "ClassifiedPosition": str(row.get("positionText", row["position"])),
            "GridPosition": float(row["position"]),
            "Q1": seg_best.get((code, 0), pd.NaT),
            "Q2": seg_best.get((code, 1), pd.NaT),
            "Q3": seg_best.get((code, 2), pd.NaT),
            "Status": "Qualified",
            "Points": 0.0,
        })
    results_df = pd.DataFrame(results_rows)
    # Fill final classification for drivers Ergast missed (e.g. no quali time)
    known = set(results_df["Abbreviation"])
    extra = [
        {"DriverNumber": str(n), "Abbreviation": a, "FullName": full_name_by_number.get(n, a),
         "TeamName": number_to_team.get(n, "N/A"), "Position": 99.0, "ClassifiedPosition": "DNQ",
         "GridPosition": 99.0, "Q1": seg_best.get((a, 0), pd.NaT), "Q2": seg_best.get((a, 1), pd.NaT),
         "Q3": seg_best.get((a, 2), pd.NaT), "Status": "Not Classified", "Points": 0.0}
        for n, a in number_to_acronym.items() if a not in known
    ]
    if extra:
        results_df = pd.concat([results_df, pd.DataFrame(extra)], ignore_index=True)
    results_df = results_df.sort_values("Position").reset_index(drop=True)
    results_df = results_df[[c for c in RESULTS_EXPORT_COLUMNS if c in results_df.columns]]

    # --- Telemetry: each driver's single fastest qualifying lap ---
    tel_frames = []
    for num_i, acronym in sorted(number_to_acronym.items()):
        drv_laps = [l for l in valid_laps if l["driver_number"] == num_i and l.get("lap_duration")]
        if not drv_laps:
            continue
        fastest = min(drv_laps, key=lambda l: l["lap_duration"])
        t0 = pd.Timestamp(fastest["date_start"])
        t1 = t0 + pd.Timedelta(seconds=fastest["lap_duration"])
        try:
            merged = _of1_fetch_telemetry(
                session_key, num_i,
                t0.isoformat().replace("+00:00", "Z"),
                t1.isoformat().replace("+00:00", "Z"),
            )
        except Exception as e:
            print(f"         telemetry fetch failed for {acronym}: {str(e)[:80]}")
            continue
        tel = _of1_build_telemetry_rows(merged, acronym, fastest["lap_number"])
        if tel is not None:
            tel_frames.append(tel)
        else:
            print(f"         no usable telemetry for {acronym}; skipped")
    tel_df = pd.concat(tel_frames, ignore_index=True) if tel_frames else pd.DataFrame()

    return laps_df, results_df, tel_df


# ---------------------------------------------------------------------------
# Tier 3 (last resort): Ergast-only construction with synthesized telemetry
# ---------------------------------------------------------------------------

def export_via_ergast(rnd, gp_name):
    erg = _ergast()

    res = erg.get_race_results(season=YEAR, round=rnd, limit=30).content[0]
    lap_times = _ergast_lap_times(erg, rnd)
    if lap_times.empty:
        return None
    pits = _ergast_pit_stops(erg, rnd)

    res_keyed = res.set_index("driverId")
    drv_meta = {}
    for drv_id in res_keyed.index:
        row = res_keyed.loc[drv_id]
        drv_meta[drv_id] = {
            "Driver": row["driverCode"],
            "FullName": f"{row['givenName']} {row['familyName']}",
            "DriverNumber": str(row.get("driverNumber", "")),
            "Team": row["constructorName"],
        }

    pit_laps = {
        drv: set(g["lap"].tolist()) for drv, g in pits.groupby("driverId") if "lap" in g.columns
    }

    stint_of, tyre_life = {}, {}
    for drv_id in drv_meta:
        if drv_id not in lap_times["driverId"].values:
            continue
        laps_for_drv = sorted(lap_times[lap_times["driverId"] == drv_id]["number"].tolist())
        stint = 0
        life = 0
        for lap in laps_for_drv:
            if lap == 1 or lap in pit_laps.get(drv_id, set()):
                stint += 1
                life = 1
            else:
                life += 1
            stint_of[(drv_id, lap)] = stint
            tyre_life[(drv_id, lap)] = life

    COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
    compound_of = {}
    for drv_id in stint_of and {k[0] for k in stint_of}:
        n_stints = 1 + max((s for (d, _), s in stint_of.items() if d == drv_id), default=0)
        base = int(hash(drv_id) % 3)
        for s in range(1, n_stints + 1):
            compound_of[(drv_id, s)] = COMPOUNDS[(base + s) % 3]

    rows = []
    cumulative = {d: pd.Timedelta(0) for d in drv_meta}
    position_by_lap = {}
    for _, r in lap_times.iterrows():
        position_by_lap[(r["driverId"], r["number"])] = r.get("position", np.nan)

    for _, r in lap_times.sort_values(["number", "position"]).iterrows():
        drv_id, lap_no = r["driverId"], int(r["number"])
        meta = drv_meta.get(drv_id)
        if meta is None:
            continue
        lap_time = r["time"]
        cumulative[drv_id] = cumulative[drv_id] + lap_time
        stint = stint_of.get((drv_id, lap_no), 1)

        thirds = lap_time / 3
        s1 = thirds * (0.95 + RNG.random() * 0.1)
        s2 = thirds * (0.95 + RNG.random() * 0.1)
        s3 = lap_time - s1 - s2

        is_pit_lap = lap_no in pit_laps.get(drv_id, set())
        rows.append({
            "Time": cumulative[drv_id],
            "Driver": meta["Driver"],
            "DriverNumber": meta["DriverNumber"],
            "LapTime": lap_time,
            "LapNumber": float(lap_no),
            "Stint": float(stint),
            "PitOutTime": pd.NaT if not is_pit_lap else cumulative[drv_id] - pd.Timedelta(seconds=2),
            "PitInTime": pd.NaT,
            "Sector1Time": s1,
            "Sector2Time": s2,
            "Sector3Time": s3,
            "Compound": compound_of.get((drv_id, stint), "MEDIUM"),
            "TyreLife": float(tyre_life.get((drv_id, lap_no), 1)),
            "Team": meta["Team"],
            "TrackStatus": "1",
            "Position": float(position_by_lap.get((drv_id, lap_no), np.nan)),
        })

    laps_df = pd.DataFrame(rows)
    # FastF1's pick_fastest() ranks laps via IsPersonalBest; supply it so the
    # exported datasets work with the dashboard's lap lookups.
    fastest_idx = laps_df.groupby("Driver")["LapTime"].idxmin()
    laps_df["IsPersonalBest"] = False
    laps_df.loc[fastest_idx, "IsPersonalBest"] = True
    laps_df = laps_df[[c for c in LAPS_EXPORT_COLUMNS if c in laps_df.columns]]

    results_rows = []
    for drv_id, row in res_keyed.iterrows():
        meta = drv_meta[drv_id]
        results_rows.append({
            "DriverNumber": meta["DriverNumber"],
            "Abbreviation": meta["Driver"],
            "FullName": meta["FullName"],
            "TeamName": meta["Team"],
            "Position": float(row["position"]),
            "ClassifiedPosition": str(row.get("positionText", row["position"])),
            "GridPosition": float(row["grid"]),
            "Status": row["status"],
            "Points": float(row["points"]),
        })
    results_df = pd.DataFrame(results_rows)
    results_df = results_df[[c for c in RESULTS_EXPORT_COLUMNS if c in results_df.columns]]

    tel_frames = []
    for drv_id, meta in drv_meta.items():
        drv_laps = laps_df[laps_df["Driver"] == meta["Driver"]]
        if drv_laps.empty:
            continue
        fastest = drv_laps.loc[drv_laps["LapTime"].idxmin()]
        tel_frames.append(_synth_telemetry(fastest, meta["Driver"]))
    tel_df = pd.concat(tel_frames, ignore_index=True) if tel_frames else pd.DataFrame()

    return laps_df, results_df, tel_df


def _synth_telemetry(fastest_lap, driver_code):
    """Synthesize plausible fastest-lap telemetry for one driver (last resort
    only — used when neither FastF1 livetiming nor OpenF1 is reachable)."""
    lap_time = pd.to_timedelta(fastest_lap["LapTime"]).total_seconds()
    n = int(min(900, max(650, lap_time * 8)))

    t = np.linspace(0, 1, n, endpoint=False)
    # Base loop perimeter ~5.5 km (typical F1 circuit); per-driver scale
    # varies the template so drivers aren't pixel-identical on the map.
    scale = 0.97 + (hash(driver_code) % 100) / 2000.0
    x = 830 * np.cos(2 * np.pi * t) * (1 + 0.18 * np.sin(6 * np.pi * t)) * scale
    y = 530 * np.sin(2 * np.pi * t) * (1 + 0.22 * np.cos(4 * np.pi * t)) * scale
    x, y = x - x.mean(), y - y.mean()

    seg = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)
    dist = np.concatenate(([0.0], np.cumsum(seg)))

    curvature = np.abs(
        np.gradient(np.unwrap(np.arctan2(np.gradient(y), np.gradient(x))), dist)
    )
    curv_smooth = pd.Series(curvature).rolling(25, min_periods=1, center=True).mean().values
    cornered = curv_smooth > np.quantile(curv_smooth, 0.55)

    v_max = 300 + (hash(driver_code) % 40)
    v_min = 95 + (hash(driver_code) % 50)
    speed = np.where(cornered, v_min + RNG.random(n) * 25, v_max - RNG.random(n) * 45)
    speed = pd.Series(speed).rolling(7, min_periods=1, center=True).mean().values

    v_safe = np.maximum(speed, 20)
    dt = np.diff(dist) / v_safe[:-1]
    time_s = np.concatenate(([0.0], np.cumsum(dt)))
    time_s *= lap_time / time_s[-1]

    throttle = np.where(cornered, RNG.random(n) * 40, 95 + RNG.random(n) * 5)
    brake = (cornered & (RNG.random(n) > 0.35)).astype(float)
    gear = np.clip(np.round(speed / 38), 1, 8).astype(int)

    return pd.DataFrame({
        "Distance": dist,
        "Speed": speed,
        "Throttle": throttle,
        "Brake": brake,
        "nGear": gear,
        "Time": pd.to_timedelta(time_s, unit="s"),
        "Driver": driver_code,
        "X": x,
        "Y": y,
        "Z": np.full(n, 400.0 + RNG.random() * 20),
    })


# ---------------------------------------------------------------------------
# Driver loop
# ---------------------------------------------------------------------------

def export_race(round_number, gp_name, slug, force=False, session_mode="race"):
    """Export one GP's session (race or qualifying) into showcase_data/.

    Race exports keep the historical {year}_{round}_{slug}_* filenames;
    qualifying exports append _quali. The two modes never overwrite each
    other, so re-running a quali export can't touch existing race files.
    """
    suffix = "" if session_mode == "race" else "_quali"
    base = f"{YEAR}_{round_number:02d}_{slug}{suffix}"
    laps_path = os.path.join(SHOWCASE_DIR, f"{base}_laps.parquet")
    if os.path.exists(laps_path) and not force:
        print(f"[skip] {base} already exported")
        return True

    ff_type = SESSION_BY_MODE[session_mode][0]
    print(f"[export] {YEAR} Round {round_number} ({session_mode}): {gp_name} -> {base}_*.parquet")
    data = None
    try:
        data = export_via_fastf1(gp_name, ff_type)
        if data is not None:
            print("         source: FastF1 live (full fidelity)")
    except Exception as e:
        print(f"         FastF1 live failed: {type(e).__name__}: {str(e)[:120]}")

    if data is None or data[0] is None or data[0].empty:
        try:
            if session_mode == "quali":
                data = export_quali_via_openf1(round_number, gp_name)
            else:
                data = export_via_openf1(round_number, gp_name)
            if data is not None:
                print("         source: OpenF1 + Ergast (real telemetry, GPS, stints)")
        except requests.RequestException as e:
            print(f"         OpenF1 failed: {type(e).__name__}: {str(e)[:120]}")
        except Exception as e:
            print(f"         OpenF1 failed: {type(e).__name__}: {str(e)[:120]}")

    if data is None or data[0] is None or data[0].empty:
        if session_mode == "quali":
            # No synthesized-telemetry last resort for quali: without real
            # Q-segment lap data the classification would be meaningless.
            print(f"[error] no qualifying data at all for {gp_name}; skipping")
            return False
        print("         falling back to Ergast-only construction (synthesized telemetry)")
        data = export_via_ergast(round_number, gp_name)

    if data is None or data[0] is None or data[0].empty:
        print(f"[error] no data at all for {gp_name}; skipping")
        return False

    laps_df, results_df, tel_df = data
    laps_df.to_parquet(laps_path, index=False)
    results_df.to_parquet(os.path.join(SHOWCASE_DIR, f"{base}_results.parquet"), index=False)
    if not tel_df.empty:
        tel_df.to_parquet(os.path.join(SHOWCASE_DIR, f"{base}_telemetry.parquet"), index=False)
    else:
        print(f"[warn] no telemetry channels for {gp_name}; wrote laps/results only")

    print(
        f"         laps={len(laps_df)} results={len(results_df)} "
        f"telemetry={0 if tel_df is None else len(tel_df)}"
    )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="re-export even if the dataset already exists")
    parser.add_argument("--session", choices=["race", "quali"], default="race",
                        dest="session_mode",
                        help="export Race sessions (default) or Qualifying sessions")
    args = parser.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)
    os.makedirs(SHOWCASE_DIR, exist_ok=True)

    failures = []
    for round_number, gp_name, slug in RACES:
        if not export_race(round_number, gp_name, slug, force=args.force,
                           session_mode=args.session_mode):
            failures.append(gp_name)

    if failures:
        print(f"\nFAILED to export: {', '.join(failures)}")
        raise SystemExit(1)
    print("\nAll exports complete.")


if __name__ == "__main__":
    main()
