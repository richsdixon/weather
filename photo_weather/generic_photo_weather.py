#!/usr/bin/env python3
"""Create a generic 168-hour photo-weather chart for an Open-Meteo geocoded place.

Run interactively with ``python generic_photo_weather.py`` or provide a search
with ``--location "Brighton"``. The generated chart is generic_photo_weather.html.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from deal_photo_weather import Location, fetch_marine_data, main

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
MARINE_NEARBY_LIMIT_KM = 10.0
PROJECT_DIR = Path(__file__).resolve().parent


def search_places(query: str) -> list[dict[str, Any]]:
    response = requests.get(
        GEOCODING_URL,
        params={"name": query, "count": 10, "language": "en", "format": "json"},
        timeout=20,
    )
    response.raise_for_status()
    return response.json().get("results", [])


def location_label(result: dict[str, Any]) -> str:
    name = str(result.get("name", "Unknown location"))
    admin1 = result.get("admin1")
    country = result.get("country")
    parts = [name]
    for part in (admin1, country):
        if part and part not in parts and part != "United Kingdom":
            parts.append(str(part))
    return ", ".join(parts)


def choose_place(results: list[dict[str, Any]], requested_result: int | None) -> dict[str, Any]:
    if not results:
        raise SystemExit("Open-Meteo found no matching locations. Try a nearby town or a longer search.")
    for index, result in enumerate(results, start=1):
        print(
            f"{index}. {location_label(result)} "
            f"({float(result['latitude']):.4f}, {float(result['longitude']):.4f})"
        )
    if requested_result is not None:
        if not 1 <= requested_result <= len(results):
            raise SystemExit(f"--result must be from 1 to {len(results)}")
        return results[requested_result - 1]
    if len(results) == 1 or not sys.stdin.isatty():
        return results[0]
    raw = input(f"Choose a result [1-{len(results)}, default 1]: ").strip()
    if not raw:
        return results[0]
    try:
        choice = int(raw)
    except ValueError as exc:
        raise SystemExit("Enter one of the displayed result numbers.") from exc
    if not 1 <= choice <= len(results):
        raise SystemExit(f"Choose a number from 1 to {len(results)}.")
    return results[choice - 1]


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius_km = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * earth_radius_km * math.asin(math.sqrt(a))


def safe_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "location"


def build_location(result: dict[str, Any]) -> Location:
    name = location_label(result)
    latitude = float(result["latitude"])
    longitude = float(result["longitude"])
    timezone_name = str(result.get("timezone") or "Europe/London")
    slug = f"{safe_slug(name)}_{latitude:.3f}_{longitude:.3f}"
    location = Location(
        key="generic",
        name=name,
        title=f"{name} Photographic Weather",
        latitude=latitude,
        longitude=longitude,
        timezone=timezone_name,
        output_file=Path("generic_photo_weather.html"),
    )

    try:
        marine_times, waves, sea_levels, marine_lat, marine_lon = fetch_marine_data(location)
    except (requests.RequestException, RuntimeError, KeyError, ValueError) as exc:
        print(f"Marine forecast unavailable; making a weather-only chart ({exc})")
        return location
    paired_values = [
        sea + wave for sea, wave in zip(sea_levels, waves) if sea is not None and wave is not None
    ]
    if not marine_times or not paired_values or marine_lat is None or marine_lon is None:
        print("Marine forecast has no complete sea-level and wave values; making a weather-only chart.")
        return location

    marine_distance = distance_km(latitude, longitude, float(marine_lat), float(marine_lon))
    if marine_distance > MARINE_NEARBY_LIMIT_KM:
        print(
            f"Nearest marine forecast grid is {marine_distance:.1f} km away "
            f"(limit {MARINE_NEARBY_LIMIT_KM:g} km); making a weather-only chart."
        )
        return location

    archive_file = PROJECT_DIR / f"generic_photo_weather_{slug}_marine_history.csv"
    location = Location(
        key=location.key,
        name=location.name,
        title=location.title,
        latitude=location.latitude,
        longitude=location.longitude,
        timezone=location.timezone,
        output_file=location.output_file,
        include_marine=True,
        marine_history_file=archive_file,
        marine_history_start_date=(datetime.now(timezone.utc) - timedelta(days=410)).date().isoformat(),
    )
    print(
        f"Marine grid is {marine_distance:.1f} km away; including sea + wave calculations. "
        f"History will be kept in {archive_file.name}."
    )
    return location


def main_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", help="Open-Meteo location search text")
    parser.add_argument("--result", type=int, help="Choose a numbered geocoding result (default 1)")
    args = parser.parse_args()

    query = args.location
    if not query:
        if not sys.stdin.isatty():
            parser.error("provide --location when running without an interactive terminal")
        query = input("Search for a town, city, or postcode: ").strip()
    if not query:
        parser.error("the location search cannot be blank")

    result = choose_place(search_places(query), args.result)
    location = build_location(result)
    main(location)


if __name__ == "__main__":
    main_cli()
