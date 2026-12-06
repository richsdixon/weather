#!/usr/bin/env python3
"""Build and query Deal's hourly historical sea-level, wave, and wind database.

The combined value used for ranking is sea_level_height_msl + wave_height.
The easterly quadrant follows the chart convention: wind from 45° through
135° inclusive (NE, E, and SE).

First build / refresh the local SQLite database and show the top 20 records in
both groups:
    python deal_wind_wave_history.py

Show the top 50 easterly cases without making API requests:
    python deal_wind_wave_history.py --no-refresh --east-only --top 50

This utility stores ERA5-Ocean wave height, Météo-France sea-level height,
and ERA5 10 m wind direction in separate columns. They come from different
Open-Meteo model grids. The database records the returned grid coordinates.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

LATITUDE = 51.223
LONGITUDE = 1.404
TIMEZONE = "UTC"
START_DATE = date(2022, 1, 1)
EAST_MIN_DEG = 45.0
EAST_MAX_DEG = 135.0
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_DB = Path(__file__).resolve().parent / "deal_wind_wave_history.sqlite3"
CHUNK_DAYS = 90


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB, help=f"SQLite file (default: {DEFAULT_DB})")
    parser.add_argument("--top", type=int, default=20, help="Number of highest records to show in each table")
    parser.add_argument("--east-only", action="store_true", help="Show only the easterly-quadrant table")
    parser.add_argument("--no-refresh", action="store_true", help="Query the local database without contacting Open-Meteo")
    parser.add_argument("--since", type=date.fromisoformat, help="Limit displayed results to this UTC date (inclusive)")
    parser.add_argument("--until", type=date.fromisoformat, help="Limit displayed results to this UTC date (inclusive)")
    parser.add_argument("--full-refresh", action="store_true", help="Refetch from 2022-01-01 instead of updating the latest week")
    return parser.parse_args()


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("""
        CREATE TABLE IF NOT EXISTS observations (
            time_utc TEXT PRIMARY KEY,
            wave_height_m REAL,
            sea_level_height_msl_m REAL,
            total_sea_plus_wave_m REAL,
            wind_direction_10m_deg REAL,
            is_easterly INTEGER
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS idx_observations_total ON observations(total_sea_plus_wave_m DESC)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_observations_east ON observations(is_easterly, total_sea_plus_wave_m DESC)")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.commit()
    return db


def get_json(session: requests.Session, url: str, params: dict[str, Any]) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = session.get(url, params=params, timeout=90)
            response.raise_for_status()
            payload = response.json()
            if payload.get("error"):
                raise RuntimeError(payload.get("reason", "Open-Meteo API error"))
            return payload
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Open-Meteo request failed after 4 attempts: {last_error}") from last_error


def as_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result and abs(result) != float("inf") else None


def utc_timestamp(value: str) -> str:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="seconds")


def fetch_chunk(session: requests.Session, start: date, end: date) -> tuple[dict[str, dict[str, float | None]], dict[str, str]]:
    date_params = {"start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": TIMEZONE}
    marine = get_json(session, MARINE_URL, {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "wave_height,sea_level_height_msl",
        "models": "era5_ocean,meteofrance_currents",
        "cell_selection": "sea",
        **date_params,
    })
    weather = get_json(session, ARCHIVE_URL, {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": "wind_direction_10m",
        "models": "era5",
        "cell_selection": "sea",
        **date_params,
    })

    marine_hourly = marine.get("hourly", {})
    weather_hourly = weather.get("hourly", {})
    wave_values = marine_hourly.get("wave_height_era5_ocean", [])
    sea_values = marine_hourly.get("sea_level_height_msl_meteofrance_currents", [])
    wind_values = weather_hourly.get("wind_direction_10m", [])

    records: dict[str, dict[str, float | None]] = {}
    for index, timestamp in enumerate(marine_hourly.get("time", [])):
        key = utc_timestamp(timestamp)
        records[key] = {
            "wave": as_float(wave_values[index]) if index < len(wave_values) else None,
            "sea": as_float(sea_values[index]) if index < len(sea_values) else None,
            "wind": None,
        }
    for index, timestamp in enumerate(weather_hourly.get("time", [])):
        key = utc_timestamp(timestamp)
        record = records.setdefault(key, {"wave": None, "sea": None, "wind": None})
        record["wind"] = as_float(wind_values[index]) if index < len(wind_values) else None

    meta = {
        "marine_grid_latitude": str(marine.get("latitude", "")),
        "marine_grid_longitude": str(marine.get("longitude", "")),
        "wind_grid_latitude": str(weather.get("latitude", "")),
        "wind_grid_longitude": str(weather.get("longitude", "")),
    }
    return records, meta


def write_chunk(db: sqlite3.Connection, records: dict[str, dict[str, float | None]], metadata: dict[str, str]) -> int:
    rows = []
    for timestamp, values in records.items():
        wave = values["wave"]
        sea = values["sea"]
        wind = values["wind"]
        total = sea + wave if sea is not None and wave is not None else None
        east = int(EAST_MIN_DEG <= wind <= EAST_MAX_DEG) if wind is not None else None
        rows.append((timestamp, wave, sea, total, wind, east))

    with db:
        db.executemany("""
            INSERT INTO observations (
                time_utc, wave_height_m, sea_level_height_msl_m,
                total_sea_plus_wave_m, wind_direction_10m_deg, is_easterly
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(time_utc) DO UPDATE SET
                wave_height_m=COALESCE(excluded.wave_height_m, observations.wave_height_m),
                sea_level_height_msl_m=COALESCE(excluded.sea_level_height_msl_m, observations.sea_level_height_msl_m),
                total_sea_plus_wave_m=COALESCE(excluded.total_sea_plus_wave_m, observations.total_sea_plus_wave_m),
                wind_direction_10m_deg=COALESCE(excluded.wind_direction_10m_deg, observations.wind_direction_10m_deg),
                is_easterly=COALESCE(excluded.is_easterly, observations.is_easterly)
        """, rows)
        db.executemany("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", metadata.items())
        db.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES ('updated_utc', ?)", (datetime.now(timezone.utc).isoformat(timespec="seconds"),))
    return len(rows)


def refresh(db: sqlite3.Connection, full_refresh: bool) -> None:
    latest_ready_date = datetime.now(timezone.utc).date() - timedelta(days=6)
    row = db.execute("SELECT MAX(time_utc) FROM observations").fetchone()
    if full_refresh or not row[0]:
        start = START_DATE
    else:
        latest_date = datetime.fromisoformat(row[0]).date()
        start = max(START_DATE, latest_date - timedelta(days=7))
    if start > latest_ready_date:
        print("Database is already current through the latest ERA5-Ocean data date.")
        return

    session = requests.Session()
    session.headers.update({"User-Agent": "DealWindWaveHistory/1.0 (Open-Meteo API client)"})
    cursor = start
    total_rows = 0
    while cursor <= latest_ready_date:
        chunk_end = min(cursor + timedelta(days=CHUNK_DAYS - 1), latest_ready_date)
        print(f"Fetching {cursor} through {chunk_end}...", flush=True)
        records, metadata = fetch_chunk(session, cursor, chunk_end)
        total_rows += write_chunk(db, records, metadata)
        cursor = chunk_end + timedelta(days=1)
    print(f"Stored or refreshed {total_rows:,} hourly rows in {db.execute('PRAGMA database_list').fetchone()[2]}.")


def query_top(db: sqlite3.Connection, limit: int, east_only: bool, since: date | None, until: date | None) -> list[sqlite3.Row]:
    clauses = ["total_sea_plus_wave_m IS NOT NULL"]
    params: list[Any] = []
    if east_only:
        clauses.append("is_easterly = 1")
    if since:
        clauses.append("time_utc >= ?")
        params.append(datetime.combine(since, datetime.min.time(), timezone.utc).isoformat(timespec="seconds"))
    if until:
        end_exclusive = datetime.combine(until + timedelta(days=1), datetime.min.time(), timezone.utc)
        clauses.append("time_utc < ?")
        params.append(end_exclusive.isoformat(timespec="seconds"))
    params.append(limit)
    return db.execute(
        f"SELECT * FROM observations WHERE {' AND '.join(clauses)} "
        "ORDER BY total_sea_plus_wave_m DESC, time_utc ASC LIMIT ?",
        params,
    ).fetchall()


def quadrant(direction: float | None) -> str:
    if direction is None:
        return "unknown"
    if 45 <= direction <= 135:
        return "E quadrant"
    labels = ((22.5, "N"), (67.5, "NE"), (112.5, "E"), (157.5, "SE"), (202.5, "S"), (247.5, "SW"), (292.5, "W"), (337.5, "NW"))
    for bound, label in labels:
        if direction < bound:
            return label
    return "N"


def show_table(title: str, rows: list[sqlite3.Row]) -> None:
    print(f"\n{title}")
    print("Rank  Date/time UTC          Total m   Sea m   Wave m   Wind°  Direction")
    print("----  -------------------  --------  ------  -------  -----  ---------")
    for rank, row in enumerate(rows, 1):
        wind = row["wind_direction_10m_deg"]
        wind_text = f"{wind:5.0f}" if wind is not None else "    —"
        print(
            f"{rank:>4}  {row['time_utc']:<19}  "
            f"{row['total_sea_plus_wave_m']:>8.2f}  "
            f"{row['sea_level_height_msl_m']:>6.2f}  "
            f"{row['wave_height_m']:>7.2f}  {wind_text}  {quadrant(wind)}"
        )
    if not rows:
        print("No complete matching records found.")


def main() -> int:
    args = parse_args()
    if args.top < 1:
        print("--top must be at least 1", file=sys.stderr)
        return 2
    if args.since and args.until and args.since > args.until:
        print("--since must be earlier than or equal to --until", file=sys.stderr)
        return 2
    if args.no_refresh and not args.database.exists():
        print(f"Database does not exist yet: {args.database}\nRun without --no-refresh to build it.", file=sys.stderr)
        return 2

    db = connect(args.database)
    try:
        if not args.no_refresh:
            refresh(db, args.full_refresh)
        count, first, last = db.execute(
            "SELECT COUNT(total_sea_plus_wave_m), MIN(time_utc), MAX(time_utc) FROM observations WHERE total_sea_plus_wave_m IS NOT NULL"
        ).fetchone()
        print(f"\nComplete sea + wave records: {count:,} ({first or 'none'} to {last or 'none'}).")
        print(f"Local SQLite database: {args.database}")
        show_table("Highest sea level + wave values — all wind directions", query_top(db, args.top, False, args.since, args.until))
        if not args.east_only:
            show_table("Highest sea level + wave values — easterly wind (45°–135° inclusive)", query_top(db, args.top, True, args.since, args.until))
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
