"""
AeroSense Phase 2 — End-to-End Smoke Tests (tests/test_smoke.py)
Verifies 3D Petterssen advection, coherent 9-member ensemble spread, RFC 7946 GeoJSON,
timezone validation, Phase 1 backward compatibility, and HYSPLIT benchmarking.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Ensure imports work whether invoked via `pytest` or `python -m pytest`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmarks.hysplit_eval import (
    evaluate_against_hysplit,
    haversine_km,
    parse_hysplit_tdump,
    write_sample_tdump,
)
from src.trajectory import (
    SpikeEvent,
    compute_back_trajectory,
    compute_trajectory_ensemble,
    create_synthetic_era5_3d_nc,
    export_trajectory_geojson,
    pressure_to_altitude_m,
)


def test_hypsometric_pressure_to_altitude():
    assert abs(pressure_to_altitude_m(1013.25)) < 1e-6
    assert 1400.0 < pressure_to_altitude_m(850.0) < 1550.0
    assert 2950.0 < pressure_to_altitude_m(700.0) < 3250.0


def test_3d_petterssen_ensemble_and_geojson(tmp_path: Path):
    nc_file = create_synthetic_era5_3d_nc(tmp_path / "era5_3d.nc")
    spike = SpikeEvent(
        station="Shivajinagar",
        lat=18.5204,
        lon=73.8567,
        timestamp="2026-12-07T18:00:00",
        pm25_ug_m3=186.4,
        start_pressure_hpa=950.0,
    )

    # Step 1 & 3: Single 3D trajectory with 300s sub-stepping
    wps = compute_back_trajectory(nc_file, spike_event=spike, hours_back=6, dt_sec=300.0)
    assert len(wps) == 7
    assert wps[0]["hour_offset"] == 0 and wps[-1]["hour_offset"] == -6
    assert wps[-1]["pressure_hpa"] != wps[0]["pressure_hpa"]  # Confirm 3D vertical motion
    assert wps[-1]["pressure_hpa"] <= 950.0                   # Terrain floor respected

    # Step 2: 9-member ensemble + coherent wind spread + Shapely convex hulls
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
    assert max_wind_spread_km > 2.0  # Coherent ±10% perturbations should not cancel out

    # Step 5: Strict RFC 7946 GeoJSON FeatureCollection export
    gj_path = tmp_path / "out.geojson"
    gj = export_trajectory_geojson(ens, output_path=gj_path)
    assert gj_path.exists()
    assert gj["type"] == "FeatureCollection"
    assert "properties" not in gj
    assert len(gj["features"]) == 18  # 1 receptor + 1 corridor + 7 hulls + 9 LineStrings


def test_timezone_and_phase1_compatibility(tmp_path: Path):
    nc_file = create_synthetic_era5_3d_nc(tmp_path / "era5_3d.nc")

    # IST timestamp aligned to IST grid works cleanly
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

    # Timestamp outside NetCDF bounds raises clear ValueError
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

def test_2d_phase1_grid_dict_spike_and_plot(tmp_path: Path):
    import pandas as pd
    import xarray as xr
    from src.trajectory import plot_back_trajectory

    # Minimal 2D Phase 1 NetCDF (u100/v100, no pressure_level dimension)
    times = pd.date_range("2026-12-07T06:00:00", periods=13, freq="1h")
    ds = xr.Dataset(
        data_vars={
            "u100": (("time", "lat", "lon"), np.full((13, 3, 3), 4.0)),
            "v100": (("time", "lat", "lon"), np.full((13, 3, 3), 3.0)),
        },
        coords={"time": times, "lat": [17.5, 18.5, 19.5], "lon": [72.8, 73.8, 74.8]},
    )
    nc_2d = tmp_path / "pune_2d.nc"
    ds.to_netcdf(nc_2d)

    # Plain dictionary matching src/air_quality.py output
    spike_dict = {
        "station": "Shivajinagar",
        "lat": 18.5204,
        "lon": 73.8567,
        "timestamp": "2026-12-07T18:00:00",
        "pm25_ug_m3": 186.4,
    }

    ens = compute_trajectory_ensemble(nc_2d, spike_dict, hours_back=6, dt_sec=300.0)
    assert ens["is_3d"] is False
    assert len(ens["central_trajectory"]) == 7

    png = plot_back_trajectory(
        ens["central_trajectory"],
        output_path=tmp_path / "traj_test.png",
        station_name=spike_dict["station"],
        pm25_spike=spike_dict["pm25_ug_m3"],
        ensemble_result=ens,
    )
    assert png.exists() and png.stat().st_size > 1000

