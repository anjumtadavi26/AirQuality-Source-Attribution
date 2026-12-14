"""Offline tests for openaq_fetch, geofence, batch_runner (no network)."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.batch_runner import demo_trajectory_fn, run_batch
from src.geofence import GeofenceEngine, haversine_km
from src.openaq_fetch import (OpenAQClient, OpenAQError, Station, detect_spikes,
                              fetch_spikes, list_stations)
from src.schemas import TrajectoryResult

GEO = Path(__file__).resolve().parents[1] / "data/geofences/pune_midc.geojson"
UTC = timezone.utc


class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._b, self.headers, self.text = status, body or {}, headers or {}, ""
    def json(self): return self._b


class FakeSession:
    def __init__(self, seq): self.seq, self.calls = list(seq), 0
    def get(self, *a, **k):
        self.calls += 1
        r = self.seq.pop(0)
        if isinstance(r, Exception): raise r
        return r


def test_retry_backoff_then_success():
    sleeps = []
    s = FakeSession([FakeResp(429), FakeResp(503), FakeResp(200, {"results": []})])
    c = OpenAQClient("k", s, sleep=sleeps.append)
    assert c._get("/locations") == {"results": []}
    assert sleeps == [1.0, 2.0]


def test_retry_gives_up_after_5():
    s = FakeSession([FakeResp(500)] * 5)
    with pytest.raises(OpenAQError):
        OpenAQClient("k", s, sleep=lambda _: None)._get("/x")
    assert s.calls == 5


def test_non_retryable_fails_fast():
    s = FakeSession([FakeResp(401)])
    with pytest.raises(OpenAQError):
        OpenAQClient("k", s, sleep=lambda _: None)._get("/x")
    assert s.calls == 1


def test_detect_spikes_threshold():
    idx = pd.date_range("2026-12-01", periods=48, freq="h", tz="UTC")
    v = pd.Series([39.0, 40.0, 41.0] * 16, index=idx)  # baseline mean 40, not flat
    v.iloc[40] = 101  # 2.525x
    v.iloc[44] = 99   # 2.475x -> no spike
    ev = detect_spikes(v, Station("1", "T", 18.5, 73.8), "pm25")
    assert [e.peak_time for e in ev] == [idx[40].to_pydatetime()]


def test_api_failure_falls_back_to_fixture():
    c = OpenAQClient("k", FakeSession([FakeResp(503)] * 5), sleep=lambda _: None)
    st = Station("103", "Hadapsar", 18.5, 73.9, {"pm25": 7, "pm10": 8})
    ev = fetch_spikes(st, datetime(2026, 12, 2, tzinfo=UTC), datetime(2026, 12, 4, tzinfo=UTC), client=c)
    assert len(ev) >= 1 and ev[0].station_id == "103"


def test_geofence_residence_and_membership():
    g = GeofenceEngine(GEO)
    assert "Chakan" in g.zones_at(18.765, 73.85)
    # parcel sits in Bhosari for 3 h, then leaves
    t0 = datetime(2026, 12, 2, 12, tzinfo=UTC)
    times = [t0 - timedelta(hours=h) for h in range(5)]
    pts = [(18.50, 73.85, 925), (18.645, 73.85, 925), (18.65, 73.86, 925), (18.655, 73.87, 925), (18.80, 73.87, 925)]
    s = g.score_trajectory(TrajectoryResult(times, pts))
    top = s[0]
    assert top.zone_name == "Pimpri-Chinchwad/Bhosari" and 90 < top.residence_minutes < 200
    assert all(0 <= x.score <= 1 for x in s)


def test_haversine():
    assert haversine_km(18.5, 73.8, 18.5, 73.8) == 0
    assert 110 < haversine_km(18, 73, 19, 73) < 112


def test_batch_isolates_failures(tmp_path):
    stations = list_stations(offline=True)
    def flaky(sp, lb):
        if sp.station_name == "Alandi": raise RuntimeError("boom")
        return demo_trajectory_fn(sp, lb)
    df = run_batch(stations, datetime(2026, 12, 2, tzinfo=UTC), datetime(2026, 12, 4, tzinfo=UTC),
                   GeofenceEngine(GEO), flaky, offline=True, out_path=tmp_path / "a.parquet")
    assert set(df.status) == {"ok", "error"}
    assert df.iloc[0].status == "ok" and (tmp_path / "a.parquet").exists()
    assert pd.read_parquet(tmp_path / "a.parquet").shape == df.shape


def test_stuck_sensor_masked_no_fake_spike():
    from src.openaq_fetch import mask_stuck_values
    idx = pd.date_range("2026-12-01", periods=48, freq="h", tz="UTC")
    v = pd.Series(40.0, index=idx) + pd.Series(range(48), index=idx) % 3
    v.iloc[30:38] = 500.0  # stuck at an absurd value for 8 h
    assert mask_stuck_values(v).iloc[30:38].isna().all()
    assert detect_spikes(v, Station("1", "T", 18.5, 73.8), "pm25") == []


def test_partial_api_data_topped_up_from_fixture():
    body = {"results": [{"id": 1, "name": "Only One", "coordinates": {"latitude": 18.5, "longitude": 73.8},
                         "sensors": [{"id": 9, "parameter": {"name": "pm25"}}]}]}
    c = OpenAQClient("k", FakeSession([FakeResp(200, body)]))
    names = {s.name for s in list_stations(c)}
    assert "Only One" in names and "Hadapsar" in names


def test_no_ensemble_scores_stay_bounded_and_geojson_zones():
    g = GeofenceEngine(GEO)
    assert len(g.names) == 6 and "Hinjawadi/Pirangut" in g.names
    t0 = datetime(2026, 12, 2, tzinfo=UTC)
    times = [t0 - timedelta(hours=h) for h in range(3)]
    s = g.score_trajectory(TrajectoryResult(times, [(18.65, 73.85, 925)] * 3))
    assert s[0].ensemble_hit_fraction is None and 0 < s[0].score <= 1


def test_top_zone_proximity_only_and_corroboration():
    df = run_batch(list_stations(offline=True), datetime(2026, 12, 2, tzinfo=UTC),
                   datetime(2026, 12, 4, tzinfo=UTC), GeofenceEngine(GEO), demo_trajectory_fn,
                   offline=True, fingerprint_fn=lambda sp, tr: 1.0)
    assert df.top_zone.notna().all() and set(df.attribution_basis) <= {"intersection", "proximity_only"}
    assert {"n_corroborating", "consensus_zone"} <= set(df.columns)
    assert (df.attribution_score <= 1).all()
