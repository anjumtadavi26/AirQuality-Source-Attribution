"""
AeroSense Phase 2 — End-to-End Smoke Tests (tests/test_smoke.py)
Verifies 3D Petterssen advection, run_trajectory() contract with src.schemas,
9-member ensemble hulls, RFC 7946 GeoJSON, Open-Meteo 2D string grids, and HYSPLIT benchmark.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.hysplit_eval import (
    evaluate_against_hysplit,
    haversine_km,
    parse_hysplit_tdump,
    write_sample_tdump,
)
from src.schemas import SpikeEvent, TrajectoryResult
from src.trajectory import (
    compute_back_trajectory,
    compute_trajectory_ensemble,
    create_synthetic_era5_3d_nc,
    export_trajectory_geojson,
    plot_back_trajectory,
    pressure_to_altitude_m,
    run_trajectory,
)


def _sample_spike() -> SpikeEvent:
    return SpikeEvent(
        station_id="pune-shivajinagar",
        station_name="Shivajinagar",
        pollutant="pm25",
        peak_time=datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc),
        baseline_value=58.0,
        spike_value=186.4,
        lat=18.5204,
        lon=73.8567,
    )


def test_hypsometric_pressure_to_altitude():
    assert abs(pressure_to_altitude_m(1013.25)) < 1e-6
    assert 1400.0 < pressure_to_altitude_m(850.0) < 1550.0
    assert 2950.0 < pressure_to_altitude_m(700.0) < 3250.0


def test_3d_petterssen_ensemble_and_geojson(tmp_path: Path):
    nc_file = create_synthetic_era5_3d_nc(tmp_path / "era5_3d.nc")
    spike = _sample_spike()

    wps = compute_back_trajectory(nc_file, spike_event=spike, hours_back=6, dt_sec=300.0)
    assert len(wps) == 7
    assert wps[0]["hour_offset"] == 0 and wps[-1]["hour_offset"] == -6
    assert wps[-1]["pressure_hpa"] != wps[0]["pressure_hpa"]
    assert wps[-1]["pressure_hpa"] <= 950.0

    ens = compute_trajectory_ensemble(nc_file, spike, hours_back=6, dt_sec=300.0)
    assert len(ens["members"]) == 9
    assert len(ens["hourly_hulls"]) == 7
    assert ens["corridor_envelope"]["type"] == "Polygon"

    central_end = ens["central_trajectory"][-1]
    wind_ends = [m["waypoints"][-1] for m in ens["members"] if m["perturbation_type"] == "wind_perturbation"]
    max_wind_spread_km = max(
        haversine_km(central_end["lat"], central_end["lon"], w["lat"], w["lon"])
        for w in wind_ends
    )
    assert max_wind_spread_km > 2.0

    gj_path = tmp_path / "out.geojson"
    gj = export_trajectory_geojson(ens, output_path=gj_path)
    assert gj_path.exists()
    assert gj["type"] == "FeatureCollection"
    assert "properties" not in gj
    assert len(gj["features"]) == 18


def test_run_trajectory_24h_contract_and_fetch_hook(tmp_path: Path, monkeypatch):
    """Task 2.1: Verify exact run_trajectory(spike, 24) -> TrajectoryResult contract."""
    from src import fetch_atmosphere

    nc_file = create_synthetic_era5_3d_nc(tmp_path / "era5_3d.nc")
    spike = _sample_spike()

    # Mock Anant's get_atmosphere_for_spike() return dict
    def _fake_get_atmosphere_for_spike(spike_time, lookback_hours=48, offline=False, **kwargs):
        return {"nc_path": str(nc_file), "dataset": xr.open_dataset(nc_file).load()}

    monkeypatch.setattr(fetch_atmosphere, "get_atmosphere_for_spike", _fake_get_atmosphere_for_spike, raising=False)

    # Exact 2-arg signature called by src/batch_runner.py
    result = run_trajectory(spike, 24)

    assert isinstance(result, TrajectoryResult)
    assert len(result.times) == 25
    assert len(result.points) == 25
    assert result.times[0] == spike.peak_time
    assert all(isinstance(t, datetime) and t.tzinfo == timezone.utc for t in result.times)
    # Confirm times are ordered strictly backward from receptor time
    assert all(result.times[i] > result.times[i + 1] for i in range(len(result.times) - 1))

    # Points are (lat, lon, pressure_hPa) tuples
    assert all(isinstance(pt, tuple) and len(pt) == 3 for pt in result.points)
    assert result.points[0][0] == pytest.approx(spike.lat)
    assert result.points[0][1] == pytest.approx(spike.lon)

    # 9 member paths, each a list of 25 (lat, lon) tuples
    assert len(result.ensemble_paths) == 9
    assert all(len(path) == 25 for path in result.ensemble_paths)
    assert all(isinstance(coord, tuple) and len(coord) == 2 for coord in result.ensemble_paths[0])

    # GeoJSON Polygon dict for ensemble corridor hull
    assert isinstance(result.ensemble_bounds, dict)
    assert result.ensemble_bounds["type"] == "Polygon"


def test_timezone_and_phase1_compatibility(tmp_path: Path):
    nc_file = create_synthetic_era5_3d_nc(tmp_path / "era5_3d.nc")

    wps_ist = compute_back_trajectory(
        nc_file,
        start_lat=18.5204,
        start_lon=73.8567,
        spike_hour="2026-12-07T18:00:00+05:30",
        hours_back=6,
        substeps_per_hour=2,
        geometry="great_circle",
        nc_timezone="Asia/Kolkata",
    )
    assert len(wps_ist) == 7

    with pytest.raises(ValueError, match="outside NetCDF time range"):
        compute_back_trajectory(nc_file, 18.5204, 73.8567, "2026-12-08T12:00:00", hours_back=6)


def test_hysplit_tdump_parser_and_haversine(tmp_path: Path):
    assert 111.0 < haversine_km(18.0, 73.8, 19.0, 73.8) < 111.4

    nc_file = create_synthetic_era5_3d_nc(tmp_path / "era5_3d.nc")
    wps = compute_back_trajectory(nc_file, 18.5204, 73.8567, "2026-12-07T18:00:00", hours_back=6)
    tdump_file = write_sample_tdump(tmp_path / "tdump_test.txt", wps, drift_deg_per_hour=0.005)

    df = parse_hysplit_tdump(tdump_file)
    assert len(df) == 7
    stats = evaluate_against_hysplit(wps, df)
    assert stats["mae_km"] > 0.0
    assert stats["rmse_km"] >= stats["mae_km"]
    assert np.isfinite(stats["max_error_km"])


def test_2d_openmeteo_string_times_dict_spike_and_plot(tmp_path: Path):
    """Verify Anant's 2D Open-Meteo format (ISO string time coords, u100/v100 only, no omega)."""
    time_strs = [t.strftime("%Y-%m-%dT%H:%M") for t in pd.date_range("2026-12-06T06:00", periods=37, freq="1h")]
    ds = xr.Dataset(
        data_vars={
            "u100": (("time", "lat", "lon"), np.full((37, 3, 3), 4.0)),
            "v100": (("time", "lat", "lon"), np.full((37, 3, 3), 3.0)),
        },
        coords={"time": time_strs, "lat": [18.35, 18.55, 18.75], "lon": [73.70, 73.95, 74.20]},
    )
    nc_2d = tmp_path / "pune_openmeteo_2d.nc"
    ds.to_netcdf(nc_2d)

    spike_dict = {
        "station": "Shivajinagar",
        "lat": 18.5204,
        "lon": 73.8567,
        "timestamp": "2026-12-07T18:00:00",
        "pm25_ug_m3": 186.4,
    }

    res = run_trajectory(_sample_spike(), lookback_hours=24, nc_file=nc_2d)
    assert len(res.times) == 25 and len(res.ensemble_paths) == 9

    ens = compute_trajectory_ensemble(nc_2d, spike_dict, hours_back=6, dt_sec=300.0)
    assert ens["is_3d"] is False
    png = plot_back_trajectory(
        ens["central_trajectory"],
        output_path=tmp_path / "traj_test.png",
        station_name=spike_dict["station"],
        pm25_spike=spike_dict["pm25_ug_m3"],
        ensemble_result=ens,
    )
    assert png.exists() and png.stat().st_size > 1000