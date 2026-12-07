"""Fetch recent Pune PM2.5 readings and identify the strongest spike.

Set OPENAQ_API_KEY in the environment to enable live OpenAQ v3 requests.
If the API key is missing or the request fails, the bundled sample CSV is used
so the project can still be demonstrated offline.

The default spike threshold (35 ug/m3) is a configurable demo threshold, not a
regulatory hourly limit. Pass a different threshold to get_pune_spike() if the
team agrees on another definition.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

API_BASE = "https://api.openaq.org/v3"
PUNE_BBOX = "73.70,18.35,74.20,18.75"  # min lon, min lat, max lon, max lat
PM25_PARAMETER_ID = 2
LOOKBACK_HOURS = 24
DEFAULT_SPIKE_THRESHOLD_UG_M3 = 35.0
REQUEST_TIMEOUT_SECONDS = 20

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = PROJECT_ROOT / "data" / "pune_sample_spikes.csv"


def _utc_iso(value: datetime) -> str:
    """Format a timezone-aware timestamp accepted by OpenAQ."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _get_json(url: str, params: dict[str, Any], api_key: str) -> dict[str, Any]:
    response = requests.get(
        url,
        params=params,
        headers={"X-API-Key": api_key},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("OpenAQ returned an unexpected response format")
    return payload


def _read_sample_csv(path: Path = SAMPLE_CSV) -> list[dict[str, Any]]:
    """Load the included offline sample records."""
    if not path.exists():
        alt_path = Path("data") / "pune_sample_spikes.csv"
        if alt_path.exists():
            path = alt_path
        else:
            return []

    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        for row in csv.DictReader(csv_file):
            try:
                rows.append(
                    {
                        "station": row["station"].strip(),
                        "lat": float(row["lat"]),
                        "lon": float(row["lon"]),
                        "timestamp": row["timestamp"].strip(),
                        "pm25_ug_m3": float(row["pm25_ug_m3"]),
                        "source": row.get("source", "sample_csv").strip(),
                    }
                )
            except (KeyError, TypeError, ValueError):
                # Skip malformed rows so one bad sample does not break the demo.
                continue
    return rows


def fetch_recent_pm25(
    lookback_hours: int = LOOKBACK_HOURS,
    *,
    api_key: str | None = None,
    sample_csv: Path = SAMPLE_CSV,
) -> list[dict[str, Any]]:
    """Fetch hourly PM2.5 values for stations inside the Pune bounding box.

    Returns one dictionary per station-hour with keys: station, lat, lon,
    timestamp, pm25_ug_m3, and source. Falls back to the sample CSV when live
    access is not configured or OpenAQ cannot be reached.
    """
    if lookback_hours < 1:
        raise ValueError("lookback_hours must be at least 1")

    key = api_key or os.getenv("OPENAQ_API_KEY")
    if not key:
        return _read_sample_csv(sample_csv)

    now = datetime.now(timezone.utc)
    common = {
        "datetime_from": _utc_iso(now - timedelta(hours=lookback_hours)),
        "datetime_to": _utc_iso(now),
    }
    try:
        locations_payload = _get_json(
            f"{API_BASE}/locations",
            {
                "bbox": PUNE_BBOX,
                "iso": "IN",
                "parameters_id": PM25_PARAMETER_ID,
                "limit": 100,
                "page": 1,
            },
            key,
        )
        locations = locations_payload.get("results", [])
        records: list[dict[str, Any]] = []

        for location in locations:
            coordinates = location.get("coordinates") or {}
            lat = coordinates.get("latitude")
            lon = coordinates.get("longitude")
            if lat is None or lon is None:
                continue

            for sensor in location.get("sensors", []):
                parameter = sensor.get("parameter") or {}
                if str(parameter.get("name", "")).lower() not in {"pm25", "pm2.5"}:
                    continue

                measurements_payload = _get_json(
                    f"{API_BASE}/sensors/{sensor['id']}/measurements/hourly",
                    {**common, "limit": 100, "page": 1},
                    key,
                )
                for item in measurements_payload.get("results", []):
                    value = item.get("value")
                    dt = item.get("datetimeFrom") or item.get("datetime") or {}
                    timestamp = dt.get("utc") if isinstance(dt, dict) else dt
                    if value is None or timestamp is None:
                        continue
                    records.append(
                        {
                            "station": location.get("name")
                            or location.get("locality")
                            or f"OpenAQ location {location.get('id')}",
                            "lat": float(lat),
                            "lon": float(lon),
                            "timestamp": timestamp,
                            "pm25_ug_m3": float(value),
                            "source": "openaq_v3",
                        }
                    )

        if records:
            return records
        # No live readings in the requested window: keep the demonstration usable.
        return _read_sample_csv(sample_csv)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        # Network/API errors should not prevent an offline class demonstration.
        return _read_sample_csv(sample_csv)


def get_pune_spike(
    target_date: str | None = None,
    *,
    threshold_ug_m3: float = DEFAULT_SPIKE_THRESHOLD_UG_M3,
    lookback_hours: int = LOOKBACK_HOURS,
    api_key: str | None = None,
    sample_csv: Path = SAMPLE_CSV,
) -> tuple[float, float, str] | None:
    """Return `(station_lat, station_lon, spike_timestamp)` or `None`.

    Among readings at or above `threshold_ug_m3`, this returns the one with
    the highest hourly PM2.5 value. `target_date` optionally filters to that
    calendar date (YYYY-MM-DD); timestamps are compared by their date prefix.
    """
    if threshold_ug_m3 < 0:
        raise ValueError("threshold_ug_m3 cannot be negative")

    readings = fetch_recent_pm25(
        lookback_hours,
        api_key=api_key,
        sample_csv=sample_csv,
    )
    if target_date:
        try:
            datetime.strptime(target_date, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("target_date must use YYYY-MM-DD format") from exc
        readings = [r for r in readings if str(r["timestamp"]).startswith(target_date)]

    candidates = [r for r in readings if r["pm25_ug_m3"] >= threshold_ug_m3]
    if not candidates:
        return None

    peak = max(candidates, key=lambda row: row["pm25_ug_m3"])
    return (peak["lat"], peak["lon"], peak["timestamp"])


if __name__ == "__main__":
    result = get_pune_spike()
    if result is None:
        print("No PM2.5 reading met the configured spike threshold.")
    else:
        lat, lon, timestamp = result
        print(f"Spike found at ({lat:.4f}, {lon:.4f}) on {timestamp}")