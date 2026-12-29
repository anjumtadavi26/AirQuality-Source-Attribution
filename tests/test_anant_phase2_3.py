"""Unit & integration tests for Anant's Phase 2/3 modules (schemas, atmosphere, fingerprinting, pipeline)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from src.fetch_atmosphere import (
    LATS,
    LONS,
    _api_base_for_date,
    get_atmosphere_data,
    get_atmosphere_for_spike,
)
from src.fingerprinting import (
    attach_tracers_from_dataset,
    classify_plume,
    fingerprint_from_spike,
    load_chemical_rules,
    safe_ratio,
    score_chemical_fingerprint,
)
from src.pipeline import make_spike_fingerprint_fn
from src.schemas import AttributionScore, SpikeEvent, TrajectoryPoint, TrajectoryResult


def _make_sample_dataset(
    times: list[str],
    so2: list[float],
    no2: list[float],
    co: list[float],
    pm25: list[float],
    pm10: list[float],
) -> xr.Dataset:
    n_t = len(times)
    zeros = np.zeros((n_t, 3, 3), dtype=float)
    pblh = np.full((n_t, 3, 3), 650.0, dtype=float)
    return xr.Dataset(
        {
            "u10": (["time", "lat", "lon"], zeros),
            "v10": (["time", "lat", "lon"], zeros),
            "u100": (["time", "lat", "lon"], zeros),
            "v100": (["time", "lat", "lon"], zeros),
            "pbl_height": (["time", "lat", "lon"], pblh),
            "pm2_5": (["time"], np.array(pm25, dtype=float)),
            "pm10": (["time"], np.array(pm10, dtype=float)),
            "so2": (["time"], np.array(so2, dtype=float)),
            "no2": (["time"], np.array(no2, dtype=float)),
            "co": (["time"], np.array(co, dtype=float)),
        },
        coords={"time": times, "lat": LATS, "lon": LONS},
    )


def _make_spike(peak_time: datetime | None = None, pollutant: str = "pm25") -> SpikeEvent:
    return SpikeEvent(
        station_id="pune-shivajinagar",
        station_name="Shivajinagar, Pune",
        pollutant=pollutant,
        peak_time=peak_time or datetime(2025, 11, 15, 12, 0, tzinfo=timezone.utc),
        baseline_value=45.0,
        spike_value=142.0,
        lat=18.5308,
        lon=73.8475,
    )


def test_schemas_roundtrip_and_compatibility():
    spike = _make_spike()
    restored = SpikeEvent.from_dict(spike.to_dict())
    assert restored == spike

    pt = TrajectoryPoint(timestamp=spike.peak_time, lat=18.55, lon=73.85)
    assert pt.level_hpa == 925.0

    traj = TrajectoryResult(
        times=[spike.peak_time],
        points=[(18.53, 73.85, 925.0)],
        ensemble_bounds={"type": "Polygon", "coordinates": []},
    )
    assert traj.ensemble_bounds is not None

    attr = AttributionScore(zone_name="Chakan MIDC", residence_minutes=45.0, proximity_km=2.1)
    assert attr.chemical_confidence is None
    assert attr.proximity_euclid_km is None
    assert attr.score == 0.0


def test_load_chemical_rules_yaml_and_fallback(tmp_path: Path):
    cfg = load_chemical_rules()
    assert cfg["thresholds"]["industrial_so2_no2_min"] == pytest.approx(0.80)
    assert cfg["weights"]["industrial"] == pytest.approx(1.0)

    fallback = load_chemical_rules(tmp_path / "does_not_exist.yaml")
    assert fallback["weights"]["default_unknown"] == pytest.approx(0.35)


def test_safe_ratio_edge_cases():
    assert safe_ratio(10.0, 2.0) == pytest.approx(5.0)
    assert safe_ratio(None, 2.0) is None
    assert safe_ratio(10.0, None) is None
    assert safe_ratio(10.0, 0.0) is None
    assert safe_ratio(10.0, -1.0) is None


@pytest.mark.parametrize(
    "kwargs,expected_label,expected_score",
    [
        ({"so2": 25.0, "no2": 20.0, "co": 180.0, "pm25": 80.0, "pm10": 100.0}, "industrial_combustion", 1.0),
        ({"so2": 5.0, "no2": 20.0, "co": 450.0, "pm25": 90.0, "pm10": 110.0}, "biomass_burning", 0.65),
        ({"so2": 3.0, "no2": 30.0, "co": 150.0, "pm25": 40.0, "pm10": 90.0}, "vehicular_traffic", 0.20),
        ({"so2": 10.0, "no2": 20.0, "co": 200.0, "pm25": 40.0, "pm10": 90.0}, "vehicular_traffic", 0.20),
        ({"so2": 10.0, "no2": 20.0, "co": 100.0, "pm25": 50.0, "pm10": 100.0}, "mixed_or_unclassified", 0.35),
    ],
)
def test_classify_plume_signatures(kwargs, expected_label, expected_score):
    label, score, ratios = classify_plume(**kwargs)
    assert label == expected_label
    assert score == pytest.approx(expected_score)
    assert "so2_to_no2" in ratios


def test_score_chemical_fingerprint_clamps_to_unit_interval():
    custom_rules = {"thresholds": {}, "weights": {"industrial": 2.5, "vehicular": -0.5}}
    assert score_chemical_fingerprint(so2=30.0, no2=20.0, rules=custom_rules) == 1.0
    assert score_chemical_fingerprint(so2=1.0, no2=20.0, rules=custom_rules) == 0.0


def test_fingerprint_from_spike_object_and_dict():
    spike = _make_spike()
    spike.so2 = 24.0
    spike.no2 = 20.0
    spike.pm25 = None  # should fall back to spike_value (142.0)
    spike.pm10 = 180.0
    assert fingerprint_from_spike(spike) == pytest.approx(1.0)

    dict_spike = {"pollutant": "pm25", "spike_value": 100.0, "so2": 2.0, "no2": 25.0}
    assert fingerprint_from_spike(dict_spike) == pytest.approx(0.20)

    assert fingerprint_from_spike({"pollutant": "o3"}) is None


def test_attach_tracers_from_dataset_nearest_hour():
    ds = _make_sample_dataset(
        times=["2025-11-15T10:00", "2025-11-15T12:00", "2025-11-15T14:00"],
        so2=[2.0, 28.0, 4.0],
        no2=[20.0, 20.0, 20.0],
        co=[120.0, 200.0, 110.0],
        pm25=[40.0, 95.0, 35.0],
        pm10=[90.0, 120.0, 80.0],
    )
    spike = _make_spike(datetime(2025, 11, 15, 12, 15, tzinfo=timezone.utc))
    attach_tracers_from_dataset(spike, ds)
    assert spike.so2 == pytest.approx(28.0)
    assert spike.no2 == pytest.approx(20.0)
    assert spike.pm25 == pytest.approx(95.0)
    assert fingerprint_from_spike(spike) == pytest.approx(1.0)


def test_fetch_atmosphere_cache_hit_and_offline_guard(tmp_path: Path, monkeypatch):
    ds = _make_sample_dataset(
        times=["2025-11-13T00:00", "2025-11-15T12:00"],
        so2=[10.0, 26.0],
        no2=[20.0, 20.0],
        co=[150.0, 190.0],
        pm25=[60.0, 90.0],
        pm10=[80.0, 110.0],
    )
    cache_file = tmp_path / "pune_grid_2025-11-13_to_2025-11-15.nc"
    ds.to_netcdf(cache_file)

    def _boom(*args, **kwargs):
        raise AssertionError("Network should not be called on cache hit")

    monkeypatch.setattr("src.fetch_atmosphere.requests.get", _boom)

    res = get_atmosphere_for_spike(
        spike_time=datetime(2025, 11, 15, 12, 0, tzinfo=timezone.utc),
        lookback_hours=48,
        save_path=tmp_path / "out.nc",
        use_cache=True,
        cache_dir=tmp_path,
        offline=True,
    )
    assert Path(res["nc_path"]).exists()
    assert res["latest_tracers"]["so2"] == pytest.approx(18.0)
    assert res["latest_tracers"]["avg_pblh"] == pytest.approx(650.0)

    with pytest.raises(FileNotFoundError):
        get_atmosphere_data("2024-01-01", save_path=None, cache_dir=tmp_path, offline=True)


def test_fetch_atmosphere_wind_vector_conversion_mocked(tmp_path: Path, monkeypatch):
    # Wind from West (270 deg) at 10 m/s -> blowing East: u = +10, v = 0
    # Wind from North (0 deg) at 5 m/s -> blowing South: u = 0, v = -5
    era5_cell = {
        "hourly": {
            "time": ["2025-11-15T00:00", "2025-11-15T01:00"],
            "wind_speed_10m": [10.0, 5.0],
            "wind_direction_10m": [270.0, 0.0],
            "wind_speed_100m": [12.0, 6.0],
            "wind_direction_100m": [270.0, 0.0],
            "boundary_layer_height": [500.0, 700.0],
        }
    }
    cams_payload = {
        "hourly": {
            "pm2_5": [85.0, 90.0],
            "pm10": [110.0, 120.0],
            "sulphur_dioxide": [24.0, 26.0],
            "nitrogen_dioxide": [20.0, 20.0],
            "carbon_monoxide": [200.0, 210.0],
        }
    }

    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_get(url, timeout=30):
        if "air-quality-api" in url:
            return _Resp(cams_payload)
        return _Resp([era5_cell for _ in range(9)])

    monkeypatch.setattr("src.fetch_atmosphere.requests.get", _fake_get)

    res = get_atmosphere_data(
        date_str="2025-11-15",
        save_path=tmp_path / "out.nc",
        use_cache=True,
        cache_dir=tmp_path,
    )
    out_ds = res["dataset"]
    assert out_ds["u10"].values[0, 0, 0] == pytest.approx(10.0, abs=1e-6)
    assert out_ds["v10"].values[0, 0, 0] == pytest.approx(0.0, abs=1e-6)
    assert out_ds["u10"].values[1, 0, 0] == pytest.approx(0.0, abs=1e-6)
    assert out_ds["v10"].values[1, 0, 0] == pytest.approx(-5.0, abs=1e-6)
    assert (tmp_path / "pune_grid_2025-11-15_to_2025-11-15.nc").exists()


def test_api_base_for_date():
    today = datetime.now(timezone.utc).date()
    assert "api.open-meteo.com" in _api_base_for_date(today)
    assert "archive-api.open-meteo.com" in _api_base_for_date(today - timedelta(days=30))


def test_pipeline_make_spike_fingerprint_fn_caches_by_day_and_degrades_gracefully(tmp_path: Path):
    ds = _make_sample_dataset(
        times=["2025-11-13T00:00", "2025-11-15T12:00"],
        so2=[4.0, 28.0],
        no2=[20.0, 20.0],
        co=[150.0, 180.0],
        pm25=[45.0, 90.0],
        pm10=[90.0, 110.0],
    )
    ds.to_netcdf(tmp_path / "pune_grid_2025-11-13_to_2025-11-15.nc")

    fp_fn = make_spike_fingerprint_fn(lookback_hours=48, cache_dir=tmp_path, use_cache=True, offline=True)
    spike_cached = _make_spike(datetime(2025, 11, 15, 12, 0, tzinfo=timezone.utc))
    assert fp_fn(spike_cached) == pytest.approx(1.0)

    # Missing cache in offline mode should degrade cleanly without crashing
    spike_missing = _make_spike(datetime(2024, 1, 10, 8, 0, tzinfo=timezone.utc))
    assert fp_fn(spike_missing) == pytest.approx(0.35)
