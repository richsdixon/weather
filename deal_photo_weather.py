#!/usr/bin/env python3
"""Create an interactive Deal (Kent) photo-weather ensemble chart.

Install the two dependencies with: python -m pip install requests plotly
Run: python deal_photo_weather.py

Thresholds are grouped in Thresholds below. The output HTML is self-contained
and can be opened locally in a browser.
"""

from __future__ import annotations

import argparse
import base64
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


LOCATIONS = {
    "deal": Location(
        key="deal", name="Deal, Kent", title="Deal Photographic Weather",
        latitude=51.223, longitude=1.404, timezone="Europe/London",
        output_file=Path("deal_photo_weather.html"), include_marine=True,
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
FORECAST_DAYS = 5
FONT_FILE = Path(__file__).resolve().parent / "fonts" / "Figtree-SemiBold.ttf"
TITLE_FONT_FILE = Path(__file__).resolve().parent / "fonts" / "Figtree-Black.ttf"

# Main event conditions use ECMWF IFS native 9 km Europe; that run does not
# populate cloud-layer members, so Golden Hour uses the global IFS ensemble.
ENSEMBLE_MODEL = "ecmwf_ifs_europe_ensemble"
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
TIMEOUT_SECONDS = 30
ENSEMBLE_RUN_URL = "https://ensemble-api.open-meteo.com/data_run/ecmwf_ifs_europe_ensemble/latest.json"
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


def parse_times(times: list[str]) -> list[datetime]:
    return [datetime.fromisoformat(value) for value in times]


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
            "ECMWF IFS ensemble",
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
        "Wind": "#E53935",
        "Mist/Fog": "#424242",
        "Frost": "#1E88E5",
        "Snowfall": "#00BCD4",
        "Heavy rain": "#43A047",
        "Golden Hour": "#D4A017",
    }
    has_data = False

    # Variables absent from the native ECMWF product are skipped with a visible note.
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
    marine_wind_directions: list[float | None] = []
    if location.include_marine:
        try:
            (marine_times, wave_heights, sea_levels, grid_latitude, grid_longitude) = fetch_marine_data(location)
            grid_locations["Marine API best match"] = (grid_latitude, grid_longitude)
            marine_length = min(len(marine_times), len(wave_heights), len(sea_levels))
            marine_times = marine_times[:marine_length]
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
                notes.append(f"Wind direction: unavailable; sea + wave line will remain dark ({exc})")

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

    # Derive bar widths from every forecast timestep, including zero-probability times.
    # Otherwise an isolated nonzero event would stretch to the next event and look smeared.
    bar_timeline = sorted({time for values in event_data.values() for time in values})
    marine_timeline = parse_times(marine_times)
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
        # Match the attached example: sea level plus the full significant wave height.
        # Colour each forecast segment red if either endpoint has an easterly
        # (NE through SE) 10 m wind direction, 45°–135° inclusive.
        segment_colors = []
        for index in range(len(marine_timeline) - 1):
            directions = marine_wind_directions[index:index + 2]
            easterly = any(direction is not None and 45.0 <= direction <= 135.0 for direction in directions)
            segment_colors.append("#d7191c" if easterly else "#111111")

        run_start = 0
        while run_start < len(segment_colors):
            color = segment_colors[run_start]
            run_end = run_start + 1
            while run_end < len(segment_colors) and segment_colors[run_end] == color:
                run_end += 1
            run_times = marine_timeline[run_start:run_end + 1]
            run_levels = total_water_level_values[run_start:run_end + 1]
            run_directions = marine_wind_directions[run_start:run_end + 1]
            direction_label = "E-quadrant wind (45°–135°)" if color == "#d7191c" else "Other wind direction"
            fig.add_trace(
                go.Scatter(
                    x=run_times,
                    y=run_levels,
                    customdata=run_directions,
                    mode="lines",
                    name="Total sea height + wave height",
                    legendgroup=marine_group,
                    yaxis="y2",
                    line={"color": color, "width": 2.5},
                    connectgaps=False,
                    showlegend=False,
                    hovertemplate=(
                        "%{x|%a %-d %b %H%M}<br>Total sea + wave: %{y:.2f} m MSL"
                        "<br>Wind direction: %{customdata:.0f}°"
                        f"<extra>{direction_label}</extra>"
                    ),
                )
            )
            run_start = run_end

    tick_start = forecast_timeline[0].replace(minute=0, second=0, microsecond=0)
    tick_start += timedelta(hours=(-tick_start.hour) % 6)
    x_tick_times = []
    while tick_start <= forecast_timeline[-1]:
        x_tick_times.append(tick_start)
        tick_start += timedelta(hours=6)
    weekday_short = ("Mo", "Tu", "We", "Th", "Fr", "Sa", "Su")
    x_tick_labels = [
        f"{weekday_short[timestamp.weekday()]} {timestamp.day:02d}/{timestamp.hour:02d}"
        for timestamp in x_tick_times
    ]
    generated_at = datetime.now(ZoneInfo(location.timezone))

    fig.update_layout(
        title={"text": location.title, "x": 0.5, "xanchor": "center", "pad": {"t": 0, "b": 0}},
        xaxis={
            # The first traces are legend-only proxies with null x-values, so do not
            # rely on Plotly's automatic axis-type detection here.
            "type": "date",
            "title": "Local date and time",
            "tickmode": "array",
            "tickvals": x_tick_times,
            "ticktext": x_tick_labels,
            "tickangle": -90,
            "range": [forecast_timeline[0], forecast_timeline[-1]],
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
        margin={"b": 145, "l": 55, "r": 20, "t": 48},
        font={"family": "Figtree", "size": 13, "color": "#17212b"},
        title_font={"family": "Figtree Black", "size": 18},
        annotations=[
            {
                "text": f"Generated {generated_at:%a %d %b %H:%M}",
                "xref": "paper",
                "yref": "paper",
                "x": 0.995,
                "y": 0.01,
                "xanchor": "right",
                "yanchor": "bottom",
                "xshift": -2,
                "yshift": 5,
                "showarrow": False,
                "font": {"family": "Figtree", "size": 9, "color": "#59636b"},
                "bgcolor": "rgba(255,255,255,0.78)",
                "borderpad": 2,
            }
        ],
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if location.include_marine:
        fig.update_layout(
            yaxis2={
                "title": "Sea Height + Waves (m MSL)",
                "overlaying": "y",
                "side": "right",
                "tick0": 0,
                "dtick": 1,
                "showgrid": False,
                "zeroline": False,
            }
        )

    disclaimer = (
        "Atmospheric bars show the percentage of returned ECMWF ensemble members meeting each hourly threshold. "
        "The native IFS ensemble may not provide every variable; unavailable series are omitted. "
        "Ground frost uses 2 m air temperature as a proxy. "
        f"Golden Hour bars show the percentage of global ECMWF IFS 0.25 ensemble members with low cloud "
        f"<{LIMITS.golden_low_cloud_max_pct:g}% and both mid and high cloud between "
        f"{LIMITS.golden_mid_high_cloud_min_pct:g}% and {LIMITS.golden_mid_high_cloud_max_pct:g}%, "
        f"during two-hour windows centered on sunrise and sunset. "
        "When bars overlap, higher values are drawn behind lower values."
    )
    if location.include_marine:
        disclaimer += (
            " The Deal marine line is sea_level_height_msl + wave_height (m MSL) from the Open-Meteo Marine API. "
            "Line segments are red when the Open-Meteo 10 m wind direction is from 45° to 135° inclusive "
            "(NE through SE), and dark grey for other or unavailable wind directions."
        )
    location_blurb = "API-selected grid coordinates — " + "; ".join(
        f"{model}: {format_coordinates(*coordinates)}" for model, coordinates in grid_locations.items()
    ) + "."
    initialization_blurb = "Forecast initialization times (UTC) — " + "; ".join(
        f"{model}: {value.strftime('%a %d %b %Y %H:%M')}"
        for model, value in initialization_times.items()
    ) + "."
    for model_name in ("ECMWF IFS ensemble", "ECMWF IFS 0.25 Golden Hour ensemble"):
        if model_name not in initialization_times:
            initialization_blurb += f" {model_name}: unavailable."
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
            '<span>Sea height + wave (red = E wind)</span></button>'
        )
    html = plot(fig, output_type="div", include_plotlyjs=True, config={"responsive": True, "displaylogo": False})
    font_data = base64.b64encode(FONT_FILE.read_bytes()).decode("ascii")
    title_font_data = base64.b64encode(TITLE_FONT_FILE.read_bytes()).decode("ascii")
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(location.title)}</title><style>
@font-face{{font-family:'Figtree';src:url(data:font/ttf;base64,{font_data}) format('truetype');font-style:normal;font-weight:600;font-display:swap}}
@font-face{{font-family:'Figtree Black';src:url(data:font/ttf;base64,{title_font_data}) format('truetype');font-style:normal;font-weight:900;font-display:swap}}
body{{font-family:'Figtree',sans-serif;font-weight:600;margin:0;padding:8px;box-sizing:border-box;color:#17212b;overflow-x:hidden}}.plotly-graph-div{{width:100%!important}}#notes{{max-width:none;padding:0 8px;font-size:.9rem;line-height:1.5;color:#43515c}}
#run-times{{max-width:none;padding:0 8px;font-size:1rem;line-height:1.5;color:#17212b;margin:.7rem 0}}
.chart-legend{{display:flex;flex-wrap:nowrap;justify-content:space-between;gap:4px 18px;width:100%;padding:0 8px;box-sizing:border-box;margin:-30px 0 14px;overflow-x:auto}}
.legend-item{{display:flex;flex:0 0 auto;align-items:center;gap:8px;min-width:0;padding:4px 0;white-space:nowrap;border:0;background:transparent;color:#17212b;font:inherit;font-size:clamp(.7rem,2.1vw,.9rem);text-align:left;cursor:pointer}}
.legend-item.is-hidden{{opacity:.4;text-decoration:line-through}}
.legend-swatch{{display:inline-block;flex:0 0 12px;width:12px;height:12px;border-radius:1px}}
.legend-marine-swatch{{display:inline-block;flex:0 0 12px;width:12px;height:3px;background:linear-gradient(90deg,#111 0 50%,#d7191c 50% 100%)}}
@media(max-width:420px){{.chart-legend{{gap:4px 12px}}.legend-item{{gap:5px}}}}
</style></head>
<body>{html}<div id="chart-legend" class="chart-legend" aria-label="Photo weather legend">{legend_items}</div>
<p id="run-times">{initialization_blurb}</p><p id="notes">{footnotes}</p>
<script>
(() => {{
  const graph = document.querySelector('.plotly-graph-div');
  const buttons = document.querySelectorAll('.legend-item');
  const attach = () => {{
    if (!graph || !graph.data || !window.Plotly) {{ requestAnimationFrame(attach); return; }}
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
