#!/usr/bin/env python3
"""Create an interactive Deal (Kent) photo-weather ensemble chart.

Install the two dependencies with: python -m pip install requests plotly
Run: python deal_photo_weather.py

Thresholds are grouped in Thresholds below. The output HTML is self-contained
and can be opened locally in a browser.
"""

from __future__ import annotations

import argparse
import csv
import base64
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
import plotly.graph_objects as go
from plotly.offline import plot


@dataclass(frozen=True)
class Location:
    key: str
    name: str
    title: str
    latitude: float
    longitude: float
    timezone: str
    output_file: Path
    include_marine: bool = False
    marine_history_file: Path | None = None
    marine_history_start_date: str | None = None


LOCATIONS = {
    "deal": Location(
        key="deal", name="Deal, Kent", title="Deal Photographic Weather",
        latitude=51.223, longitude=1.404, timezone="Europe/London",
        output_file=Path("deal_photo_weather.html"), include_marine=True,
        marine_history_file=Path(__file__).resolve().parent / "marine_history.csv",
    ),
    "pevensey_bay": Location(
        key="pevensey_bay", name="Pevensey Bay", title="Pevensey Bay Photographic Weather",
        latitude=50.81242, longitude=0.34864, timezone="Europe/London",
        output_file=Path("pevensey_bay_photo_weather.html"), include_marine=True,
        marine_history_file=Path(__file__).resolve().parent / "pevensey_bay_marine_history.csv",
        marine_history_start_date="2025-11-08",
    ),
    "london": Location(
        key="london", name="Central London", title="Central London Photographic Weather",
        latitude=51.50853, longitude=-0.12574, timezone="Europe/London",
        output_file=Path("central_london_photo_weather.html"),
    ),
    "knutsford": Location(
        key="knutsford", name="Knutsford, Cheshire", title="Knutsford Photographic Weather",
        latitude=53.30289, longitude=-2.37482, timezone="Europe/London",
        output_file=Path("knutsford_photo_weather.html"),
    ),
}
FORECAST_DAYS = 8
FORECAST_HORIZON_HOURS = 168
FONT_FILE = Path(__file__).resolve().parent / "fonts" / "Figtree-SemiBold.ttf"
TITLE_FONT_FILE = Path(__file__).resolve().parent / "fonts" / "Figtree-Black.ttf"

# Use the global ensemble for every location so all chart variables reach T+168.
ENSEMBLE_MODEL = "ecmwf_ifs025"
ENSEMBLE_DISPLAY_NAME = "ECMWF IFS 0.25 ensemble"
GOLDEN_HOUR_MODEL = "ecmwf_ifs025"
GOLDEN_HOUR_CLOUDS = ("cloud_cover_low", "cloud_cover_mid", "cloud_cover_high")


@dataclass(frozen=True)
class Thresholds:
    # A member counts when its hourly forecast is strictly above the threshold.
    wind_gust_mph: float = 40.0
    fog_visibility_m: float = 1000.0
    ground_frost_temp_c: float = 0.0
    snowfall_cm: float = 0.1
    heavy_rain_mm_per_hour: float = 4.0
    golden_low_cloud_max_pct: float = 15.0
    golden_mid_high_cloud_min_pct: float = 25.0
    golden_mid_high_cloud_max_pct: float = 65.0
    golden_hour_window_hours: float = 1.0


LIMITS = Thresholds()
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT_SECONDS = 30
HISTORICAL_START_DATE = "2022-11-23"
MARINE_HISTORY_ARCHIVE = Path(__file__).resolve().parent / "marine_history.csv"
MARINE_HISTORY_MODELS = "ecmwf_wam,ecmwf_wam025,best_match,meteofrance_currents"
ENSEMBLE_RUN_URL = "https://ensemble-api.open-meteo.com/data_run/ecmwf_ifs025/latest.json"
GOLDEN_HOUR_RUN_URL = "https://ensemble-api.open-meteo.com/data_run/ecmwf_ifs025/latest.json"


def get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(payload.get("reason", "Open-Meteo returned an API error"))
    return payload


def member_series(hourly: dict[str, Any], variable: str) -> list[list[float | None]]:
    """Return one series per ensemble member, tolerating different member key styles."""
    keys = [key for key in hourly if key == variable or key.startswith(variable + "_")]
    keys.sort(key=lambda key: ("member" not in key, key))
    result: list[list[float | None]] = []
    for key in keys:
        values = hourly.get(key)
        if isinstance(values, list):
            result.append(values)
    return result


def member_probability(series: list[list[float | None]], test) -> list[float | None]:
    if not series:
        return []
    length = min(map(len, series))
    probabilities = []
    for index in range(length):
        values = [member[index] for member in series if member[index] is not None]
        probabilities.append(
            100.0 * sum(bool(test(value)) for value in values) / len(values) if values else None
        )
    return probabilities


def fetch_ensemble_variable(
    variable: str, location: Location, wind_unit: str = "mph"
) -> tuple[list[str], list[list[float | None]], float | None, float | None]:
    params = {
        "latitude": location.latitude,
        "longitude": location.longitude,
        "timezone": location.timezone,
        "forecast_days": FORECAST_DAYS,
        "models": ENSEMBLE_MODEL,
        "hourly": variable,
        "wind_speed_unit": wind_unit,
        "precipitation_unit": "mm",
    }
    data = get_json(ENSEMBLE_URL, params)
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    series = member_series(hourly, variable)
    if not series:
        raise RuntimeError(f"No member series returned for {variable}")
    return times, series, data.get("latitude"), data.get("longitude")


def fetch_golden_hour_clouds(
    location: Location,
) -> tuple[list[str], dict[str, list[list[float | None]]], float | None, float | None]:
    """Fetch member cloud layers from global ECMWF IFS (the regional run is null)."""
    data = get_json(
        ENSEMBLE_URL,
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "timezone": location.timezone,
            "forecast_days": FORECAST_DAYS,
            "models": GOLDEN_HOUR_MODEL,
            "hourly": ",".join(GOLDEN_HOUR_CLOUDS),
        },
    )
    hourly = data.get("hourly", {})
    members = {variable: member_series(hourly, variable) for variable in GOLDEN_HOUR_CLOUDS}
    if any(not series for series in members.values()):
        raise RuntimeError("ECMWF IFS global cloud-layer members were not returned")
    return hourly.get("time", []), members, data.get("latitude"), data.get("longitude")


def fetch_sunrise_sunset(
    location: Location,
) -> tuple[list[datetime], float | None, float | None]:
    """Fetch local sunrise and sunset times for the forecast period."""
    data = get_json(
        FORECAST_URL,
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "timezone": location.timezone,
            "forecast_days": FORECAST_DAYS,
            "daily": "sunrise,sunset",
        },
    )
    daily = data.get("daily", {})
    sunrise = daily.get("sunrise", [])
    sunset = daily.get("sunset", [])
    events = [
        datetime.fromisoformat(value)
        for pair in zip(sunrise, sunset)
        for value in pair
        if value is not None
    ]
    if not events:
        raise RuntimeError("Open-Meteo returned no sunrise or sunset times")
    return events, data.get("latitude"), data.get("longitude")


def golden_hour_probabilities(
    times: list[str],
    cloud_members: dict[str, list[list[float | None]]],
    solar_events: list[datetime],
) -> dict[datetime, float | None]:
    """Calculate joint cloud-condition probability in two-hour sunrise/sunset windows."""
    parsed_times = parse_times(times)
    low_members = cloud_members["cloud_cover_low"]
    mid_members = cloud_members["cloud_cover_mid"]
    high_members = cloud_members["cloud_cover_high"]
    member_count = min(len(low_members), len(mid_members), len(high_members))
    probabilities: dict[datetime, float | None] = {}
    for time_index, timestamp in enumerate(parsed_times):
        in_window = any(
            event - timedelta(hours=LIMITS.golden_hour_window_hours)
            <= timestamp
            < event + timedelta(hours=LIMITS.golden_hour_window_hours)
            for event in solar_events
        )
        if not in_window:
            continue
        eligible = []
        met = 0
        for member_index in range(member_count):
            try:
                low = low_members[member_index][time_index]
                mid = mid_members[member_index][time_index]
                high = high_members[member_index][time_index]
            except IndexError:
                continue
            if low is None or mid is None or high is None:
                continue
            eligible.append(member_index)
            if (
                low < LIMITS.golden_low_cloud_max_pct
                and LIMITS.golden_mid_high_cloud_min_pct <= mid <= LIMITS.golden_mid_high_cloud_max_pct
                and LIMITS.golden_mid_high_cloud_min_pct <= high <= LIMITS.golden_mid_high_cloud_max_pct
            ):
                met += 1
        probabilities[timestamp] = 100.0 * met / len(eligible) if eligible else None
    return probabilities


def fetch_marine_data(location: Location) -> tuple[
    list[str], list[float | None], list[float | None], float | None, float | None
]:
    """Fetch waves and sea level together from the Marine API best-match forecast."""
    data = get_json(
        MARINE_URL,
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "timezone": location.timezone,
            "forecast_days": FORECAST_DAYS,
            # ECMWF WAM does not provide sea_level_height_msl. Best match returns
            # both series in one forecast response, so the derived line is coherent.
            "hourly": "wave_height,sea_level_height_msl",
        },
    )
    hourly = data.get("hourly", {})
    return (
        hourly.get("time", []),
        hourly.get("wave_height", []),
        hourly.get("sea_level_height_msl", []),
        data.get("latitude"),
        data.get("longitude"),
    )


def fetch_wind_direction(location: Location) -> tuple[list[str], list[float | None], float | None, float | None]:
    """Fetch hourly 10 m wind direction, in degrees clockwise from north."""
    data = get_json(
        FORECAST_URL,
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "timezone": location.timezone,
            "forecast_days": FORECAST_DAYS,
            "hourly": "wind_direction_10m",
        },
    )
    hourly = data.get("hourly", {})
    return (
        hourly.get("time", []),
        hourly.get("wind_direction_10m", []),
        data.get("latitude"),
        data.get("longitude"),
    )


def _historical_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def fetch_historical_marine_chunk(
    location: Location, start_date: str, end_date: str
) -> list[dict[str, Any]]:
    """Fetch historical total-water-level components with the attached model fallback order."""
    data = get_json(
        MARINE_URL,
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "hourly": "wave_height,sea_level_height_msl",
            "models": MARINE_HISTORY_MODELS,
            "cell_selection": "sea",
            "timezone": "UTC",
            "start_date": start_date,
            "end_date": end_date,
        },
    )
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    wave_suffixes = ("_ecmwf_wam", "_ecmwf_wam025", "_marine_best_match")
    sea_level_suffixes = ("_meteofrance_currents", "_marine_best_match", "_ecmwf_wam025", "_ecmwf_wam")

    def first_value(variable: str, suffixes: tuple[str, ...], index: int) -> float | None:
        for suffix in suffixes:
            values = hourly.get(variable + suffix, [])
            if index < len(values):
                value = _historical_float(values[index])
                if value is not None:
                    return value
        return None

    records = []
    for index, timestamp in enumerate(times):
        wave_height = first_value("wave_height", wave_suffixes, index)
        sea_level = first_value("sea_level_height_msl", sea_level_suffixes, index)
        if wave_height is not None and sea_level is not None:
            records.append({
                "time": datetime.fromisoformat(timestamp).replace(tzinfo=timezone.utc).isoformat(),
                "wave_height": wave_height,
                "sea_level_height_msl": sea_level,
            })
    return records


def fetch_historical_wind_chunk(
    location: Location, start_date: str, end_date: str
) -> dict[str, float | None]:
    """Fetch hourly ERA5 10 m wind direction for one historical date range."""
    data = get_json(
        ARCHIVE_URL,
        {
            "latitude": location.latitude,
            "longitude": location.longitude,
            "hourly": "wind_direction_10m",
            "models": "era5",
            "cell_selection": "sea",
            "timezone": "UTC",
            "start_date": start_date,
            "end_date": end_date,
        },
    )
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    directions = hourly.get("wind_direction_10m", [])
    return {
        datetime.fromisoformat(timestamp).replace(tzinfo=timezone.utc).isoformat():
            _historical_float(directions[index]) if index < len(directions) else None
        for index, timestamp in enumerate(times)
    }


def read_marine_history(archive_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not archive_path.exists():
        return records
    with archive_path.open("r", newline="", encoding="utf-8") as archive:
        for row in csv.DictReader(archive):
            wave_height = _historical_float(row.get("wave_height"))
            sea_level = _historical_float(row.get("sea_level_height_msl"))
            if wave_height is not None and sea_level is not None:
                records[row["time"]] = {
                    "time": row["time"],
                    "wave_height": wave_height,
                    "sea_level_height_msl": sea_level,
                    "wind_direction_10m_deg": _historical_float(row.get("wind_direction_10m_deg")),
                }
    return records


def write_marine_history(archive_path: Path, records: dict[str, dict[str, Any]]) -> None:
    """Write observations plus empirical percentile ranks for each component.

    A percentile rank is the percentage of archived values less than or equal
    to the row's value, rounded to the nearest 0.1 percentage point.
    """
    wave_values = sorted(
        float(record["wave_height"])
        for record in records.values()
        if record.get("wave_height") is not None
    )
    sea_level_values = sorted(
        float(record["sea_level_height_msl"])
        for record in records.values()
        if record.get("sea_level_height_msl") is not None
    )
    temporary_path = archive_path.with_suffix(archive_path.suffix + ".tmp")
    fieldnames = (
        "time",
        "wave_height",
        "sea_level_height_msl",
        "wave_height_percentile",
        "sea_level_height_msl_percentile",
        "wind_direction_10m_deg",
    )
    with temporary_path.open("w", newline="", encoding="utf-8") as archive:
        writer = csv.DictWriter(archive, fieldnames=fieldnames)
        writer.writeheader()
        for timestamp in sorted(records):
            record = records[timestamp]
            wave = _historical_float(record.get("wave_height"))
            sea_level = _historical_float(record.get("sea_level_height_msl"))
            wave_percentile = (
                round(100.0 * bisect_right(wave_values, wave) / len(wave_values), 1)
                if wave is not None and wave_values else None
            )
            sea_level_percentile = (
                round(100.0 * bisect_right(sea_level_values, sea_level) / len(sea_level_values), 1)
                if sea_level is not None and sea_level_values else None
            )
            writer.writerow({
                "time": timestamp,
                "wave_height": wave,
                "sea_level_height_msl": sea_level,
                "wave_height_percentile": f"{wave_percentile:.1f}" if wave_percentile is not None else "",
                "sea_level_height_msl_percentile": f"{sea_level_percentile:.1f}" if sea_level_percentile is not None else "",
                "wind_direction_10m_deg": record.get("wind_direction_10m_deg"),
            })
    temporary_path.replace(archive_path)


def update_marine_history(location: Location) -> list[dict[str, Any]]:
    """Backfill once and then incrementally keep the hourly marine archive current."""
    archive_path = location.marine_history_file or MARINE_HISTORY_ARCHIVE
    records = read_marine_history(archive_path)
    now_utc = datetime.now(timezone.utc)
    yesterday = (now_utc - timedelta(days=1)).date()
    history_start = location.marine_history_start_date or HISTORICAL_START_DATE
    default_start = datetime.strptime(history_start, "%Y-%m-%d").date()
    valid_times = sorted(datetime.fromisoformat(timestamp) for timestamp in records)
    ranges: list[tuple[datetime.date, datetime.date]] = []

    if valid_times:
        first_date = valid_times[0].date()
        last_date = valid_times[-1].date()
        if first_date > default_start:
            ranges.append((default_start, first_date))
        if last_date < yesterday:
            ranges.append((last_date, yesterday))
    else:
        ranges.append((default_start, yesterday))

    for range_start, range_end in ranges:
        cursor = range_start
        while cursor <= range_end:
            chunk_end = min(cursor + timedelta(days=364), range_end)
            print(f"Fetching historical marine data {cursor} to {chunk_end}...")
            rows = fetch_historical_marine_chunk(
                location, cursor.isoformat(), chunk_end.isoformat()
            )
            for row in rows:
                records[row["time"]] = row
            if rows:
                write_marine_history(archive_path, records)
            cursor = chunk_end + timedelta(days=1)

    if ranges and not records:
        raise RuntimeError("Open-Meteo returned no complete historical sea-level and wave values")

    # Backfill or extend wind direction independently from the marine dataset.
    # This is ERA5 10 m wind direction; the API may not yet have its latest days.
    missing_wind_times = [
        timestamp for timestamp, record in records.items()
        if record.get("wind_direction_10m_deg") is None
    ]
    if missing_wind_times:
        first_missing = min(datetime.fromisoformat(value).date() for value in missing_wind_times)
        last_missing = max(datetime.fromisoformat(value).date() for value in missing_wind_times)
        cursor = first_missing
        while cursor <= last_missing:
            chunk_end = min(cursor + timedelta(days=364), last_missing)
            try:
                wind_by_time = fetch_historical_wind_chunk(
                    location, cursor.isoformat(), chunk_end.isoformat()
                )
            except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
                print(f"Historical wind direction unavailable for {cursor} to {chunk_end}: {exc}")
                break
            updated = 0
            for timestamp, direction in wind_by_time.items():
                if timestamp in records and direction is not None:
                    records[timestamp]["wind_direction_10m_deg"] = direction
                    updated += 1
            print(f"Added wind direction to {updated:,} rows for {cursor} to {chunk_end}.")
            cursor = chunk_end + timedelta(days=1)

    # Also rewrite when no new dates were fetched, so old archives gain all
    # derived columns and percentile ranks stay current as history grows.
    write_marine_history(archive_path, records)
    if ranges:
        print(f"Saved {len(records):,} hourly records to {archive_path}.")
    return [records[timestamp] for timestamp in sorted(records)]


def historical_sea_wave_sum_percentile(
    records: list[dict[str, Any]], percentile: float
) -> tuple[float | None, int]:
    """Return a percentile of the historical sea-level-plus-wave sums."""
    values = sorted(
        float(record["sea_level_height_msl"]) + float(record["wave_height"])
        for record in records
        if record.get("sea_level_height_msl") is not None and record.get("wave_height") is not None
    )
    if not values:
        return None, 0
    rank = (len(values) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(values) - 1)
    fraction = rank - lower
    return values[lower] + fraction * (values[upper] - values[lower]), len(values)


def historical_daily_sea_wave_maxima(
    records: list[dict[str, Any]], local_timezone: str
) -> list[float]:
    """Return one maximum sea-level-plus-wave sum per local day, in ascending order."""
    maxima_by_day: dict[str, float] = {}
    day_timezone = ZoneInfo(local_timezone)
    for record in records:
        sea_level = _historical_float(record.get("sea_level_height_msl"))
        wave_height = _historical_float(record.get("wave_height"))
        if sea_level is None or wave_height is None:
            continue
        try:
            timestamp = datetime.fromisoformat(str(record["time"]))
        except (KeyError, TypeError, ValueError):
            continue
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        day = timestamp.astimezone(day_timezone).date().isoformat()
        total = sea_level + wave_height
        maxima_by_day[day] = max(total, maxima_by_day.get(day, float("-inf")))
    return sorted(maxima_by_day.values())


def historical_daily_exceedance_levels(
    sorted_maxima: list[float], annual_exceedance_rates: tuple[int, ...] = (5, 2)
) -> dict[int, float]:
    """Estimate daily-maximum levels exceeded about N times in a 365.2425-day year."""
    if not sorted_maxima:
        return {}
    levels: dict[int, float] = {}
    for rate in annual_exceedance_rates:
        probability = max(0.0, min(1.0, 1.0 - rate / 365.2425))
        position = (len(sorted_maxima) - 1) * probability
        lower = int(position)
        upper = min(lower + 1, len(sorted_maxima) - 1)
        fraction = position - lower
        levels[rate] = sorted_maxima[lower] + fraction * (sorted_maxima[upper] - sorted_maxima[lower])
    return levels


def rank_against_daily_maxima(value: float | None, sorted_maxima: list[float]) -> str:
    """Return a competition rank (1 is highest) for a forecast value."""
    if value is None or not sorted_maxima:
        return "Unavailable"
    rank = len(sorted_maxima) - bisect_right(sorted_maxima, value) + 1
    return f"{rank}/{len(sorted_maxima)}"


def parse_times(times: list[str]) -> list[datetime]:
    return [datetime.fromisoformat(value) for value in times]


COMPASS_POINTS_16 = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)
EASTERLY_COMPASS_POINTS = frozenset({"NE", "ENE", "E", "ESE", "SE"})


def compass_point_16(degrees: float | None) -> str:
    """Round a wind-from bearing to the nearest of 16 compass points."""
    if degrees is None or not math.isfinite(float(degrees)):
        return "Unavailable"
    index = int(math.floor(((float(degrees) % 360.0) + 11.25) / 22.5)) % 16
    return COMPASS_POINTS_16[index]


def format_coordinates(latitude: float | None, longitude: float | None) -> str:
    if latitude is None or longitude is None:
        return "not returned by API"
    lat_direction = "N" if latitude >= 0 else "S"
    lon_direction = "E" if longitude >= 0 else "W"
    return f"{abs(latitude):.4f}° {lat_direction}, {abs(longitude):.4f}° {lon_direction}"


def fetch_initialization_times() -> tuple[dict[str, datetime], list[str]]:
    """Fetch the initialization time for each model from Open-Meteo run metadata."""
    times: dict[str, datetime] = {}
    errors: list[str] = []
    sources = [
        (
            ENSEMBLE_DISPLAY_NAME,
            ENSEMBLE_RUN_URL,
            "reference_time",
            False,
        ),
        (
            "ECMWF IFS 0.25 Golden Hour ensemble",
            GOLDEN_HOUR_RUN_URL,
            "reference_time",
            False,
        ),
    ]
    for model_name, url, key, is_unix_time in sources:
        try:
            metadata = get_json(url, {})
            value = metadata[key]
            if is_unix_time:
                initialized = datetime.fromtimestamp(float(value), tz=timezone.utc)
            else:
                initialized = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
                if initialized.tzinfo is None:
                    initialized = initialized.replace(tzinfo=timezone.utc)
                else:
                    initialized = initialized.astimezone(timezone.utc)
            times[model_name] = initialized
        except (requests.RequestException, RuntimeError, KeyError, TypeError, ValueError, OSError) as exc:
            errors.append(f"{model_name} initialization time: unavailable ({exc})")
    return times, errors


def main(location: Location) -> None:
    event_data: dict[str, dict[datetime, float | None]] = {}
    notes: list[str] = []
    grid_locations: dict[str, tuple[float | None, float | None]] = {}
    colors = {
        "Wind": "#000000",
        "Mist/Fog": "#808080",
        "Frost": "#1E88E5",
        "Snowfall": "#00BCD4",
        "Heavy rain": "#43A047",
        "Golden Hour": "#D4A017",
    }
    has_data = False

    # Variables absent from the selected ECMWF product are skipped with a visible note.
    definitions = [
        ("wind_gusts_10m", "Wind", lambda v: v > LIMITS.wind_gust_mph),
        ("visibility", "Mist/Fog", lambda v: v < LIMITS.fog_visibility_m),
        # The native ensemble does not report frost directly; 2 m air temperature is
        # used as a practical proxy and is named accordingly in the legend.
        ("temperature_2m", "Frost", lambda v: v < LIMITS.ground_frost_temp_c),
        ("snowfall", "Snowfall", lambda v: v > LIMITS.snowfall_cm),
        ("rain", "Heavy rain", lambda v: v > LIMITS.heavy_rain_mm_per_hour),
    ]

    for variable, label, test in definitions:
        event_data[label] = {}
        try:
            times, members, grid_latitude, grid_longitude = fetch_ensemble_variable(variable, location)
            grid_locations["ECMWF ensemble"] = (grid_latitude, grid_longitude)
            values = member_probability(members, test)
            event_data[label].update(zip(parse_times(times[: len(values)]), values))
            has_data = True
        except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
            notes.append(f"{label}: unavailable ({exc})")

    golden_label = "Golden Hour"
    event_data[golden_label] = {}
    try:
        cloud_times, cloud_members, cloud_latitude, cloud_longitude = fetch_golden_hour_clouds(location)
        solar_events, solar_latitude, solar_longitude = fetch_sunrise_sunset(location)
        grid_locations["ECMWF IFS 0.25 Golden Hour ensemble"] = (cloud_latitude, cloud_longitude)
        grid_locations["Sunrise / sunset"] = (solar_latitude, solar_longitude)
        event_data[golden_label] = golden_hour_probabilities(cloud_times, cloud_members, solar_events)
        has_data = has_data or bool(event_data[golden_label])
    except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
        notes.append(f"Golden Hour: unavailable ({exc})")

    marine_times: list[str] = []
    total_water_level_values: list[float | None] = []
    sea_level_values: list[float | None] = []
    wave_height_values: list[float | None] = []
    marine_wind_directions: list[float | None] = []
    if location.include_marine:
        try:
            (marine_times, wave_heights, sea_levels, grid_latitude, grid_longitude) = fetch_marine_data(location)
            grid_locations["Marine API best match"] = (grid_latitude, grid_longitude)
            marine_length = min(len(marine_times), len(wave_heights), len(sea_levels))
            marine_times = marine_times[:marine_length]
            sea_level_values = sea_levels[:marine_length]
            wave_height_values = wave_heights[:marine_length]
            total_water_level_values = [
                sea_level + wave_height if sea_level is not None and wave_height is not None else None
                for sea_level, wave_height in zip(sea_levels[:marine_length], wave_heights[:marine_length])
            ]
            has_data = has_data or any(value is not None for value in total_water_level_values)
        except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
            notes.append(f"Marine sea + wave line: unavailable ({exc})")

        if marine_times:
            try:
                wind_times, wind_directions, wind_latitude, wind_longitude = fetch_wind_direction(location)
                grid_locations["10 m wind direction"] = (wind_latitude, wind_longitude)
                directions_by_time = dict(zip(parse_times(wind_times), wind_directions))
                marine_wind_directions = [directions_by_time.get(timestamp) for timestamp in parse_times(marine_times)]
            except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
                marine_wind_directions = [None] * len(marine_times)
                notes.append(f"Wind direction: unavailable; sea + wave line will remain normal width ({exc})")

    sea_wave_sum_p98: float | None = None
    sea_wave_sum_history_count = 0
    marine_history_start: str | None = None
    marine_history_end: str | None = None
    historical_daily_maxima: list[float] = []
    if location.include_marine:
        try:
            marine_history = update_marine_history(location)
            sea_wave_sum_p98, sea_wave_sum_history_count = historical_sea_wave_sum_percentile(
                marine_history, 0.98
            )
            historical_daily_maxima = historical_daily_sea_wave_maxima(
                marine_history, location.timezone
            )
            if marine_history:
                marine_history_start = marine_history[0]["time"][:10]
                marine_history_end = marine_history[-1]["time"][:10]
            if sea_wave_sum_p98 is None:
                notes.append("Historical marine percentiles unavailable: no complete component values returned")
        except (requests.RequestException, RuntimeError, KeyError, ValueError, OSError) as exc:
            notes.append(f"Historical sea + wave percentile unavailable ({exc})")

    if not has_data:
        raise SystemExit("No data could be retrieved. Check your internet connection and model availability.")

    initialization_times, initialization_errors = fetch_initialization_times()
    notes.extend(initialization_errors)

    # Create one hidden legend proxy per condition, then one bar trace per timestamp/condition.
    # The visible legend is a CSS grid below the Plotly graph, avoiding overlap with
    # the vertical time labels on narrow screens.
    # At each timestamp, draw larger bars first (behind) and smaller bars last (in front).
    fig = go.Figure()
    for label, color in colors.items():
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=label,
                legendgroup=label,
                showlegend=False,
                marker={"color": color, "opacity": 0.9, "symbol": "square", "size": 10},
            )
        )

    marine_timeline = parse_times(marine_times)
    marine_group = "Total water level"
    # Draw the wave contribution before the atmospheric bars so overlapping bars remain visible.
    if marine_timeline and total_water_level_values:
        wave_segment_styles: list[str | None] = []
        for index in range(len(marine_timeline) - 1):
            sea_points = sea_level_values[index:index + 2]
            wave_points = wave_height_values[index:index + 2]
            total_points = total_water_level_values[index:index + 2]
            valid = (
                len(sea_points) == 2
                and len(wave_points) == 2
                and len(total_points) == 2
                and all(value is not None for value in sea_points + wave_points + total_points)
            )
            if not valid:
                wave_segment_styles.append(None)
                continue
            sum_is_top_2pct = sea_wave_sum_p98 is not None and any(
                value > sea_wave_sum_p98 for value in total_points
            )
            wave_segment_styles.append(
                "rgba(215,25,28,0.50)" if sum_is_top_2pct else "rgba(128,128,128,0.50)"
            )

        run_start = 0
        while run_start < len(wave_segment_styles):
            fill_color = wave_segment_styles[run_start]
            if fill_color is None:
                run_start += 1
                continue
            run_end = run_start + 1
            while run_end < len(wave_segment_styles) and wave_segment_styles[run_end] == fill_color:
                run_end += 1
            area_times = marine_timeline[run_start:run_end + 1]
            area_sea_levels = sea_level_values[run_start:run_end + 1]
            area_total_levels = total_water_level_values[run_start:run_end + 1]
            fig.add_trace(
                go.Scatter(
                    x=area_times + area_times[::-1],
                    y=area_total_levels + area_sea_levels[::-1],
                    mode="lines",
                    line={"width": 0, "color": "rgba(0,0,0,0)"},
                    fill="toself",
                    fillcolor=fill_color,
                    name="Wave height contribution",
                    legendgroup=marine_group,
                    yaxis="y2",
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            run_start = run_end

    # Derive bar widths from every forecast timestep, including zero-probability times.
    # Otherwise an isolated nonzero event would stretch to the next event and look smeared.
    bar_timeline = sorted({time for values in event_data.values() for time in values})
    forecast_timeline = sorted(set(bar_timeline) | set(marine_timeline))
    widths_ms: dict[datetime, int] = {}
    for index, timestamp in enumerate(bar_timeline):
        gaps = []
        if index:
            gaps.append((timestamp - bar_timeline[index - 1]).total_seconds() * 1000)
        if index + 1 < len(bar_timeline):
            gaps.append((bar_timeline[index + 1] - timestamp).total_seconds() * 1000)
        widths_ms[timestamp] = int(min(gaps) * 0.8) if gaps else 45 * 60 * 1000

    for timestamp in bar_timeline:
        bars = [
            (values[timestamp], label)
            for label, values in event_data.items()
            if timestamp in values and values[timestamp] is not None
        ]
        for probability, label in sorted(bars, reverse=True):
            fig.add_trace(
                go.Bar(
                    x=[timestamp],
                    y=[probability],
                    width=[widths_ms[timestamp]],
                    name=label,
                    legendgroup=label,
                    showlegend=False,
                    marker={"color": colors[label], "opacity": 0.78, "line": {"width": 0}},
                    hovertemplate=(
                        "%{x|%a %-d %b %H%M}<br>%{y:.0f}%"
                        "<extra>" + label + "</extra>"
                    ),
                )
            )
    if marine_timeline and total_water_level_values:
        marine_group = "Total water level"

        # The sea-level line is blue for NE-through-SE winds, black otherwise,
        # and gets thicker during those easterly segments.
        sea_segment_styles: list[tuple[str, bool] | None] = []
        for index in range(len(marine_timeline) - 1):
            sea_points = sea_level_values[index:index + 2]
            total_points = total_water_level_values[index:index + 2]
            if len(sea_points) < 2 or len(total_points) < 2 or any(value is None for value in sea_points + total_points):
                sea_segment_styles.append(None)
                continue
            segment_directions = marine_wind_directions[index:index + 2]
            is_easterly = any(
                compass_point_16(direction) in EASTERLY_COMPASS_POINTS
                for direction in segment_directions
            )
            line_color = "#1565c0" if is_easterly else "#111111"
            sea_segment_styles.append((line_color, is_easterly))

        run_start = 0
        while run_start < len(sea_segment_styles):
            style = sea_segment_styles[run_start]
            if style is None:
                run_start += 1
                continue
            color, is_easterly = style
            run_end = run_start + 1
            while run_end < len(sea_segment_styles) and sea_segment_styles[run_end] == style:
                run_end += 1
            run_times = marine_timeline[run_start:run_end + 1]
            run_sea_levels = sea_level_values[run_start:run_end + 1]
            run_total_levels = total_water_level_values[run_start:run_end + 1]
            run_wave_heights = wave_height_values[run_start:run_end + 1]
            run_directions = marine_wind_directions[run_start:run_end + 1]
            run_customdata = [
                [
                    compass_point_16(direction),
                    wave,
                    total,
                    rank_against_daily_maxima(total, historical_daily_maxima),
                ]
                for direction, wave, total in zip(run_directions, run_wave_heights, run_total_levels)
            ]
            fig.add_trace(
                go.Scatter(
                    x=run_times,
                    y=run_sea_levels,
                    customdata=run_customdata,
                    mode="lines",
                    name="Sea-level component",
                    legendgroup=marine_group,
                    yaxis="y2",
                    line={"color": color, "width": 5.0 if is_easterly else 2.5},
                    connectgaps=False,
                    showlegend=False,
                    hovertemplate=(
                        "%{x|%a %-d %b %H%M}<br>Sea level: %{y:.2f} m"
                        "<br>Wave height: %{customdata[1]:.2f} m"
                        "<br>Sea + wave: %{customdata[2]:.2f} m"
                        "<br>Sea Rank: %{customdata[3]}"
                        "<br>Wind from: %{customdata[0]}"
                        "<extra></extra>"
                    ),
                )
            )
            run_start = run_end

    generated_at = datetime.now(ZoneInfo(location.timezone))
    visible_end = forecast_timeline[-1]
    horizon_end = (
        datetime.now(timezone.utc) + timedelta(hours=FORECAST_HORIZON_HOURS)
    ).astimezone(ZoneInfo(location.timezone)).replace(tzinfo=None)
    visible_end = min(visible_end, horizon_end)

    tick_start = forecast_timeline[0].replace(minute=0, second=0, microsecond=0)
    tick_start += timedelta(hours=(-tick_start.hour) % 6)
    x_tick_times = []
    while tick_start <= visible_end:
        x_tick_times.append(tick_start)
        tick_start += timedelta(hours=6)
    weekday_short = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
    x_tick_labels = [
        f"{weekday_short[timestamp.weekday()]} {timestamp.day:02d}/{timestamp.hour:02d}"
        for timestamp in x_tick_times
    ]
    # Begin at the latest local 6-hour boundary at or before now (00, 06, 12, 18).
    visible_start = generated_at.replace(
        hour=(generated_at.hour // 6) * 6,
        minute=0,
        second=0,
        microsecond=0,
        tzinfo=None,
    )
    visible_start = max(visible_start, forecast_timeline[0])
    three_day_end = min(
        forecast_timeline[-1],
        visible_start.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=3),
    )

    fig.update_layout(
        xaxis={
            # The first traces are legend-only proxies with null x-values, so do not
            # rely on Plotly's automatic axis-type detection here.
            "type": "date",
            "title": "Local date and time",
            "tickmode": "array",
            "tickvals": x_tick_times,
            "ticktext": x_tick_labels,
            "tickangle": -90,
            "range": [visible_start, visible_end],
            "automargin": True,
        },
        yaxis={
            "title": "Weather % Chance",
            "range": [0, 100],
            "ticksuffix": "%",
            "tick0": 0,
            "dtick": 20,
            "showgrid": True,
            "layer": "above traces",
            "zeroline": True,
        },
        barmode="overlay",
        bargap=0,
        hovermode="closest",
        showlegend=False,
        margin={"b": 145, "l": 55, "r": 20, "t": 12},
        font={"family": "Figtree", "size": 13, "color": "#17212b"},
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if location.include_marine:
        marine_return_levels = historical_daily_exceedance_levels(historical_daily_maxima)
        marine_axis_values = [
            value
            for value in [*sea_level_values, *total_water_level_values]
            if value is not None and math.isfinite(value)
        ]
        marine_axis_min = min(0.0, math.floor(min(marine_axis_values)) - 0.2) if marine_axis_values else 0.0
        axis_candidates = [4.2, *(value + 0.2 for value in marine_axis_values)]
        axis_candidates.extend(value + 0.2 for value in marine_return_levels.values())
        marine_axis_max = max(axis_candidates)
        fig.update_layout(
            yaxis2={
                "title": "Sea Height + Waves (m)",
                "overlaying": "y",
                "side": "right",
                "range": [marine_axis_min, marine_axis_max],
                "tick0": 0,
                "dtick": 1,
                "showgrid": False,
                "zeroline": False,
            }
        )
        return_level_colors = {5: "#D97706", 2: "#C62828"}
        for exceedances_per_year, threshold in marine_return_levels.items():
            line_color = return_level_colors.get(exceedances_per_year, "#C62828")
            fig.add_shape(
                type="line",
                xref="paper",
                x0=0,
                x1=1,
                yref="y2",
                y0=threshold,
                y1=threshold,
                line={"color": line_color, "width": 1.2, "dash": "dash"},
                layer="above",
            )
            fig.add_annotation(
                xref="paper",
                x=0.99,
                yref="y2",
                y=threshold,
                xanchor="right",
                yanchor="bottom",
                text=f"{exceedances_per_year}/year: {threshold:.2f} m",
                showarrow=False,
                font={"family": "Figtree", "size": 10, "color": line_color},
                bgcolor="rgba(255,255,255,0.82)",
                borderpad=2,
            )

    disclaimer = (
        "Atmospheric bars show the percentage of returned ECMWF ensemble members meeting each hourly threshold. "
        "The selected IFS ensemble may not provide every variable; unavailable series are omitted. "
        "Ground frost uses 2 m air temperature as a proxy. "
        f"Golden Hour bars show the percentage of global ECMWF IFS 0.25 ensemble members with low cloud "
        f"<{LIMITS.golden_low_cloud_max_pct:g}% and both mid and high cloud between "
        f"{LIMITS.golden_mid_high_cloud_min_pct:g}% and {LIMITS.golden_mid_high_cloud_max_pct:g}%, "
        f"during two-hour windows centered on sunrise and sunset. "
        "When bars overlap, higher values are drawn behind lower values."
    )
    if location.include_marine:
        disclaimer += f" The {location.name} marine output combines sea_level_height_msl and wave_height (m) from Open-Meteo."
        if sea_wave_sum_p98 is not None:
            disclaimer += (
                f" The sea-level line is blue for wind from NE through SE, and black otherwise. "
                f"The 50%-transparent wave fill is red when the sea-level-plus-wave sum exceeds its historical 98th percentile ({sea_wave_sum_p98:.2f} m), and grey otherwise. "
                f"The sum threshold uses {sea_wave_sum_history_count:,} historical sea-level-plus-wave sums "
                f"from {marine_history_start} to {marine_history_end}."
            )
        if marine_return_levels:
            return_level_text = " and ".join(
                f"{rate} times/year at {height:.2f} m" for rate, height in marine_return_levels.items()
            )
            disclaimer += (
                f" Dashed sea + wave guide lines show historical daily-maximum levels: {return_level_text}."
            )
        disclaimer += (
            " The sea-level line is thicker when 10 m wind rounds to NE, ENE, E, ESE, or SE."
            f" Hover Sea Rank compares the forecast sea + wave sum with one historical maximum per {location.name} local day; rank 1 is highest."
        )
    location_blurb = "API-selected grid coordinates — " + "; ".join(
        f"{model}: {format_coordinates(*coordinates)}" for model, coordinates in grid_locations.items()
    ) + "."
    initialization_blurb = "Forecast initialization times (UTC) — " + "; ".join(
        f"{model}: {value.strftime('%a %d %b %Y %H:%M')}"
        for model, value in initialization_times.items()
    ) + "."
    for model_name in (ENSEMBLE_DISPLAY_NAME, "ECMWF IFS 0.25 Golden Hour ensemble"):
        if model_name not in initialization_times:
            initialization_blurb += f" {model_name}: unavailable."
    disclaimer += (
        " These charts show the forecast through 168 hours using the global ECMWF IFS 0.25° "
        "ensemble (about 25 km) for atmospheric and Golden Hour probabilities."
    )
    if location.include_marine:
        initialization_blurb += " Marine API best-match initialization time: not reported by the API."
    footnotes = "<br>".join([location_blurb, disclaimer, *notes])
    legend_items = "".join(
        f'<button class="legend-item" type="button" data-group="{escape(label, quote=True)}" '
        f'aria-pressed="true"><span class="legend-swatch" style="background:{color}"></span>'
        f'<span>{escape(label)}</span></button>'
        for label, color in colors.items()
    )
    if location.include_marine:
        legend_items += (
            '<button class="legend-item" type="button" data-group="Total water level" '
            'aria-pressed="true"><span class="legend-marine-swatch"></span>'
            '<span>Sea level (blue for NE–SE wind) · sea + wave sum &gt;98th percentile</span></button>'
        )
    legend_class = "chart-legend chart-legend-deal" if location.include_marine else "chart-legend"
    html = plot(fig, output_type="div", include_plotlyjs=True, config={"responsive": True, "displaylogo": False})
    font_data = base64.b64encode(FONT_FILE.read_bytes()).decode("ascii")
    title_font_data = base64.b64encode(TITLE_FONT_FILE.read_bytes()).decode("ascii")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(location.title)}</title><style>
@font-face{{font-family:'Figtree';src:url(data:font/ttf;base64,{font_data}) format('truetype');font-style:normal;font-weight:600;font-display:swap}}
@font-face{{font-family:'Figtree Black';src:url(data:font/ttf;base64,{title_font_data}) format('truetype');font-style:normal;font-weight:900;font-display:swap}}
body{{font-family:'Figtree',sans-serif;font-weight:600;margin:0;padding:8px;box-sizing:border-box;color:#17212b;overflow-x:hidden}}.plotly-graph-div{{width:100%!important}}#notes{{max-width:none;padding:0 8px;font-size:.9rem;line-height:1.5;color:#43515c}}
.chart-header{{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:6px;padding:0 8px;margin:0 0 -4px;min-height:30px;position:relative;z-index:2}}
.chart-title{{margin:0;text-align:center;white-space:nowrap;font-family:'Figtree Black',sans-serif;font-size:clamp(.78rem,3vw,1.125rem);font-weight:900;line-height:1.15}}
.generated-label{{justify-self:end;text-align:right;white-space:nowrap;color:#59636b;font-size:clamp(.55rem,1.8vw,.72rem)}}
#forecast-range{{justify-self:start;max-width:100%;font:inherit;font-size:clamp(.65rem,2vw,.8rem);color:#17212b;background:#fff;border:1px solid #b8c1c9;border-radius:4px;padding:4px 6px}}
#run-times{{max-width:none;padding:0 8px;font-size:1rem;line-height:1.5;color:#17212b;margin:.7rem 0}}
.chart-legend{{display:flex;flex-wrap:nowrap;justify-content:space-between;gap:4px 18px;width:100%;padding:0 8px;box-sizing:border-box;margin:-30px 0 14px;overflow-x:auto}}
.legend-item{{display:flex;flex:0 0 auto;align-items:center;gap:8px;min-width:0;padding:4px 0;white-space:nowrap;border:0;background:transparent;color:#17212b;font:inherit;font-size:clamp(.7rem,2.1vw,.9rem);text-align:left;cursor:pointer}}
.chart-legend-deal{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));grid-auto-flow:row}}
.chart-legend-deal .legend-item[data-group="Total water level"]{{grid-column:span 2}}
.legend-item.is-hidden{{opacity:.4;text-decoration:line-through}}
.legend-swatch{{display:inline-block;flex:0 0 12px;width:12px;height:12px;border-radius:1px}}
.legend-marine-swatch{{display:inline-block;flex:0 0 14px;width:14px;height:12px;background:linear-gradient(to bottom,transparent 38%,#111 38% 54%,transparent 54%) 0 0/4px 12px no-repeat,linear-gradient(to bottom,transparent 38%,#1565c0 38% 54%,transparent 54%) 4px 0/5px 12px no-repeat,linear-gradient(to bottom,transparent 38%,#d7191c 38% 54%,transparent 54%) 9px 0/5px 12px no-repeat,linear-gradient(to bottom,transparent 22%,rgba(215,25,28,.5) 22% 80%,transparent 80%) 0 0/7px 12px no-repeat,linear-gradient(to bottom,transparent 22%,rgba(128,128,128,.5) 22% 80%,transparent 80%) 7px 0/7px 12px no-repeat}}
@media(max-width:420px){{.chart-legend{{gap:4px 12px}}.legend-item{{gap:5px}}}}
</style></head>
<body><header class="chart-header"><select id="forecast-range" aria-label="Forecast range"><option value="3">3 days (including today)</option><option value="7" selected>7 days</option></select><h1 class="chart-title">{escape(location.title)}</h1><span class="generated-label">Generated {generated_at:%a %d %b %H:%M}</span></header>{html}<div id="chart-legend" class="{legend_class}" aria-label="Photo weather legend">{legend_items}</div>
<p id="run-times">{initialization_blurb}</p><p id="notes">{footnotes}</p>
<script>
(() => {{
  const graph = document.querySelector('.plotly-graph-div');
  const buttons = document.querySelectorAll('.legend-item');
  const rangeSelect = document.querySelector('#forecast-range');
  const rangeStart = '{visible_start:%Y-%m-%dT%H:%M:%S}';
  const rangeEnds = {{
    3: '{three_day_end:%Y-%m-%dT%H:%M:%S}',
    7: '{visible_end:%Y-%m-%dT%H:%M:%S}'
  }};
  const attach = () => {{
    if (!graph || !graph.data || !window.Plotly) {{ requestAnimationFrame(attach); return; }}
    rangeSelect.addEventListener('change', () => {{
      Plotly.relayout(graph, {{'xaxis.range': [rangeStart, rangeEnds[rangeSelect.value]]}});
    }});
    buttons.forEach(button => button.addEventListener('click', () => {{
      const group = button.dataset.group;
      const indices = graph.data.reduce((found, trace, index) => {{
        if (trace.legendgroup === group) found.push(index);
        return found;
      }}, []);
      const visible = button.getAttribute('aria-pressed') !== 'true';
      Plotly.restyle(graph, {{visible: visible ? true : 'legendonly'}}, indices);
      button.setAttribute('aria-pressed', String(visible));
      button.classList.toggle('is-hidden', !visible);
    }}));
  }};
  attach();
}})();
</script></body></html>"""
    location.output_file.write_text(document, encoding="utf-8")
    print(f"Wrote {location.output_file.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a photographic weather forecast chart.")
    parser.add_argument("--location", choices=LOCATIONS, default="deal")
    args = parser.parse_args()
    main(LOCATIONS[args.location])
