"""OpenAQ v3 client, spike detection and offline fallback (Anshul).

* Retries: exponential backoff (1 s, x2, max 5 attempts) on HTTP 429/500/502/503
  and on connection errors / timeouts. ``Retry-After`` is honoured.
* Spike rule: PM2.5 or PM10 > 2.5 x trailing 24 h mean (current hour excluded).
* Fallback: any OpenAQError -> data/fixtures/openaq_pune_sample.json.

Auth: set OPENAQ_API_KEY in the environment (never commit it).
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd
import requests

from src.schemas import SpikeEvent

log = logging.getLogger(__name__)

BASE_URL = "https://api.openaq.org/v3"
RETRY_STATUS = {429, 500, 502, 503}
SPIKE_PARAMS = ("pm25", "pm10")
PUNE_BBOX = (73.6, 18.25, 74.2, 18.90)  # minlon, minlat, maxlon, maxlat
FIXTURE_PATH = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "openaq_pune_sample.json"


class OpenAQError(RuntimeError):
    pass


@dataclass
class Station:
    id: str
    name: str
    lat: float
    lon: float
    sensors: Dict[str, int] = field(default_factory=dict)  # parameter -> sensor id


class OpenAQClient:
    def __init__(self, api_key: Optional[str] = None, session: Optional[requests.Session] = None,
                 max_attempts: int = 5, initial_wait: float = 1.0, backoff_factor: float = 2.0,
                 timeout: float = 20.0, sleep: Callable[[float], None] = time.sleep):
        self.api_key = api_key or os.getenv("OPENAQ_API_KEY")
        self.session = session or requests.Session()
        self.max_attempts, self.initial_wait = max_attempts, initial_wait
        self.backoff_factor, self.timeout, self._sleep = backoff_factor, timeout, sleep

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        headers = {"X-API-Key": self.api_key} if self.api_key else {}
        wait, last = self.initial_wait, "unknown"
        for attempt in range(1, self.max_attempts + 1):
            retry_after = None
            try:
                r = self.session.get(f"{BASE_URL}{path}", params=params, headers=headers,
                                     timeout=self.timeout)
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in RETRY_STATUS:
                    raise OpenAQError(f"HTTP {r.status_code} for {path}: {r.text[:200]}")
                last = f"HTTP {r.status_code}"
                ra = r.headers.get("Retry-After")
                retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
            except (requests.ConnectionError, requests.Timeout) as e:
                last = type(e).__name__
            if attempt == self.max_attempts:
                break
            delay = retry_after if retry_after is not None else wait
            log.warning("OpenAQ %s (%s), retry %d/%d in %.1fs", path, last, attempt,
                        self.max_attempts - 1, delay)
            self._sleep(delay)
            wait *= self.backoff_factor
        raise OpenAQError(f"OpenAQ request failed after {self.max_attempts} attempts: {last}")

    def get_stations(self, bbox=PUNE_BBOX, limit: int = 1000) -> List[Station]:
        data = self._get("/locations", {"bbox": ",".join(map(str, bbox)), "limit": limit})
        out = []
        for loc in data.get("results", []):
            sensors = {s["parameter"]["name"]: s["id"] for s in loc.get("sensors", [])
                       if s.get("parameter", {}).get("name") in SPIKE_PARAMS}
            if not sensors:
                continue
            c = loc["coordinates"]
            out.append(Station(str(loc["id"]), loc.get("name") or str(loc["id"]),
                               c["latitude"], c["longitude"], sensors))
        return out

    def get_hourly(self, sensor_id: int, start: datetime, end: datetime,
                   page_size: int = 1000) -> pd.Series:
        """Hourly values for one sensor as a UTC-indexed Series."""
        rows, page = [], 1
        while True:
            data = self._get(f"/sensors/{sensor_id}/hours", {
                "datetime_from": start.isoformat(), "datetime_to": end.isoformat(),
                "limit": page_size, "page": page})
            res = data.get("results", [])
            for r in res:
                ts = (r.get("period", {}).get("datetimeFrom", {}) or {}).get("utc") \
                     or (r.get("datetime", {}) or {}).get("utc")
                if ts is not None and r.get("value") is not None and r["value"] >= 0:
                    rows.append((pd.Timestamp(ts), float(r["value"])))
            if len(res) < page_size:
                break
            page += 1
        if not rows:
            return pd.Series(dtype=float)
        s = pd.Series(dict(rows)).sort_index()
        s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
        return s


# ------------------------------------------------------------ data quality
def mask_stuck_values(series: pd.Series, max_repeat: int = 6) -> pd.Series:
    """NaN-out runs of >= max_repeat identical consecutive readings (flat/stuck/repeating
    sensor). Such runs would otherwise corrupt the rolling baseline or fake a spike."""
    if series.empty:
        return series
    s = series.sort_index().astype(float)
    run_id = (s != s.shift()).cumsum()
    run_len = s.groupby(run_id).transform("size")
    out = s.mask(run_len >= max_repeat)
    if out.isna().sum() > s.isna().sum():
        log.warning("Masked %d stuck readings", int(out.isna().sum() - s.isna().sum()))
    return out


# ----------------------------------------------------------------- detection
def detect_spikes(series: pd.Series, station: Station, pollutant: str, factor: float = 2.5,
                  window: str = "24h", min_periods: int = 12,
                  search_start: Optional[datetime] = None) -> List[SpikeEvent]:
    """One SpikeEvent per contiguous run of exceedances (the run's peak hour)."""
    if series.empty:
        return []
    s = mask_stuck_values(series).dropna()
    if s.empty:
        return []
    baseline = s.rolling(window, min_periods=min_periods, closed="left").mean()
    flag = (s > factor * baseline) & baseline.notna()
    if search_start is not None:  # first 24 h are baseline-only history
        flag &= s.index >= pd.Timestamp(search_start)
    events, run = [], []
    prev = None
    for ts, f in flag.items():
        contiguous = prev is not None and (ts - prev) <= pd.Timedelta(hours=1)
        if f:
            if run and not contiguous:
                events.append(run); run = []
            run.append(ts)
        elif run:
            events.append(run); run = []
        prev = ts
    if run:
        events.append(run)
    out = []
    for r in events:
        peak = s.loc[r].idxmax()
        out.append(SpikeEvent(station.id, station.name, pollutant, peak.to_pydatetime(),
                              round(float(baseline.loc[peak]), 2), round(float(s.loc[peak]), 2),
                              station.lat, station.lon))
    return out


# ------------------------------------------------------------------- fixture
def load_fixture(path: Path = FIXTURE_PATH):
    """Returns (stations, {(station_id, parameter): hourly Series})."""
    raw = json.loads(Path(path).read_text())
    stations = {s["id"]: Station(s["id"], s["name"], s["lat"], s["lon"]) for s in raw["stations"]}
    df = pd.DataFrame(raw["measurements"])
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    series = {}
    for (sid, par), g in df.groupby(["station_id", "parameter"]):
        series[(sid, par)] = g.set_index("datetime")["value"].sort_index()
        stations[sid].sensors[par] = 0
    return list(stations.values()), series


MIN_STATIONS = 3  # fewer than this from the API is treated as partial data


def list_stations(client: Optional[OpenAQClient] = None, offline: bool = False) -> List[Station]:
    """API stations, topped up from the fixture list when OpenAQ returns partial data
    (empty, fewer than MIN_STATIONS, or a failure). Matching is by case-insensitive name."""
    fixture = load_fixture()[0]
    if offline:
        return fixture
    try:
        live = (client or OpenAQClient()).get_stations()
    except (OpenAQError, requests.RequestException) as e:
        log.warning("OpenAQ unavailable (%s); using fixture station list", e)
        return fixture
    if len(live) < MIN_STATIONS:
        known = {s.name.lower() for s in live}
        extra = [s for s in fixture if s.name.lower() not in known]
        log.warning("OpenAQ returned %d stations; adding %d from fixture", len(live), len(extra))
        live = live + extra
    return live


def fetch_spikes(station: Station, start: datetime, end: datetime,
                 client: Optional[OpenAQClient] = None, offline: bool = False,
                 factor: float = 2.5) -> List[SpikeEvent]:
    """Spike events at one station inside [start, end]; falls back to fixtures on API failure."""
    start = start if start.tzinfo else start.replace(tzinfo=timezone.utc)
    end = end if end.tzinfo else end.replace(tzinfo=timezone.utc)
    events: List[SpikeEvent] = []
    fixture = None
    for pollutant in SPIKE_PARAMS:
        series = pd.Series(dtype=float)
        has_sensor = bool(station.sensors.get(pollutant))
        if not offline and not has_sensor:  # partial OpenAQ metadata -> local data for this pollutant
            fixture = fixture or load_fixture()
            series = fixture[1].get((station.id, pollutant), pd.Series(dtype=float))
            series = series[(series.index >= start - timedelta(hours=24)) & (series.index <= end)]
        elif not offline:
            try:
                series = (client or OpenAQClient()).get_hourly(
                    station.sensors[pollutant], start - timedelta(hours=24), end)
            except (OpenAQError, requests.RequestException) as e:
                log.warning("OpenAQ failed for %s/%s (%s); fixture fallback", station.name, pollutant, e)
                offline = True
        if offline:
            fixture = fixture or load_fixture()
            series = fixture[1].get((station.id, pollutant), pd.Series(dtype=float))
            series = series[(series.index >= start - timedelta(hours=24)) & (series.index <= end)]
        events += detect_spikes(series, station, pollutant, factor, search_start=start)
    return _merge_pollutants(sorted(events, key=lambda e: e.peak_time))


def _merge_pollutants(events: List[SpikeEvent], gap_hours: float = 2.0) -> List[SpikeEvent]:
    """PM2.5 and PM10 usually spike together; keep one event (largest spike/baseline ratio)
    per station episode so the same trajectory is not computed twice."""
    out: List[SpikeEvent] = []
    for e in events:
        ratio = lambda x: x.spike_value / max(x.baseline_value, 1e-9)  # noqa: E731
        if out and out[-1].station_id == e.station_id and \
                (e.peak_time - out[-1].peak_time) <= timedelta(hours=gap_hours):
            if ratio(e) > ratio(out[-1]):
                out[-1] = e
        else:
            out.append(e)
    return out
