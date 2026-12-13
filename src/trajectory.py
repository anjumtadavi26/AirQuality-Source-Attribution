"""
AeroSense — Localized Urban AQI Predictor (Phase 2)
3D Lagrangian Back-Trajectory Engine, 9-Member Uncertainty Ensemble & GeoJSON Exporter

Supports:
  - Phase 1 2D grids (time, lat, lon) with u100/v100
  - Phase 2 3D ERA5 pressure-level grids (time, pressure_level, lat, lon) with u, v, w (omega)
  - Direct SpikeEvent ingestion (dict or object from src/air_quality.py)
  - 2nd-order Petterssen Predictor-Corrector with dynamic sub-stepping (default dt = 300 s)
  - 9-member ensemble (1 central + 4 spatial ±0.02° + 4 coherent wind ±10%) & Shapely convex hulls
  - RFC 7946 GeoJSON FeatureCollection export for Streamlit dashboard hand-off
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, mapping

# Physical constants
R_EARTH_M = 6_371_000.0
R_DRY_AIR = 287.05       # J / (kg * K)
GRAVITY = 9.80665        # m / s^2
P0_HPA = 1013.25         # Standard sea-level pressure (hPa)
T_STD_K = 288.15         # Standard mean temperature (K)
PUNE_SURFACE_HPA = 950.0 # Approximate Pune terrain pressure (~560 m MSL)
SECONDS_PER_HOUR = 3600.0
DEFAULT_DT_SEC = 300.0   # 5-minute dynamic sub-step
ZERO_TOL = 1e-12


@dataclass
class SpikeEvent:
    """Standardized spike record from src/air_quality.py (or dict adapter)."""

    station: str
    lat: float
    lon: float
    timestamp: str
    pm25_ug_m3: float
    start_pressure_hpa: float = PUNE_SURFACE_HPA

    @classmethod
    def from_input(cls, event: Any) -> "SpikeEvent":
        """Accept a SpikeEvent instance, dataclass/object, or dict from air_quality.py."""
        if isinstance(event, cls):
            return event

        def _get(obj: Any, keys: tuple[str, ...], default: Any = None) -> Any:
            for k in keys:
                if isinstance(obj, dict) and k in obj and obj[k] is not None:
                    return obj[k]
                if hasattr(obj, k) and getattr(obj, k) is not None:
                    return getattr(obj, k)
            return default

        lat = _get(event, ("lat", "latitude"))
        lon = _get(event, ("lon", "longitude"))
        ts = _get(event, ("timestamp", "spike_hour", "time", "datetime"))
        if lat is None or lon is None or ts is None:
            raise ValueError("SpikeEvent must provide lat, lon, and timestamp.")

        return cls(
            station=str(_get(event, ("station", "station_name", "location"), "Pune Station")),
            lat=float(lat),
            lon=float(lon),
            timestamp=str(ts),
            pm25_ug_m3=float(_get(event, ("pm25_ug_m3", "pm25", "value", "concentration"), 0.0)),
            start_pressure_hpa=float(_get(event, ("start_pressure_hpa", "pressure_hpa"), PUNE_SURFACE_HPA)),
        )


def pressure_to_altitude_m(
    pressure_hpa: float,
    temp_k: float = T_STD_K,
    p0_hpa: float = P0_HPA,
) -> float:
    """
    Barometric hypsometric equation converting pressure (hPa) to geometric altitude MSL (m):
        z = (R_d * T / g) * ln(p0 / p)
    """
    p_safe = max(float(pressure_hpa), 1.0)
    return float((R_DRY_AIR * temp_k / GRAVITY) * np.log(p0_hpa / p_safe))


def _standardize_dataset(ds: xr.Dataset) -> tuple[xr.Dataset, bool]:
    """Normalize ERA5 / Open-Meteo / CAMS coordinate and variable names and sort ascending."""
    rename_map: dict[str, str] = {}

    # Coordinates
    for src, dst in (
        ("latitude", "lat"),
        ("longitude", "lon"),
        ("valid_time", "time"),
        ("pressure_level", "level"),
        ("isobaricInhPa", "level"),
        ("plev", "level"),
        ("pressure", "level"),
    ):
        if src in ds.coords and dst not in ds.coords:
            rename_map[src] = dst

    # Horizontal wind aliases -> u, v
    for src in ("u_component_of_wind", "u_component_of_wind_100m", "u100", "U"):
        if src in ds.data_vars and "u" not in ds.data_vars:
            rename_map[src] = "u"
            break
    for src in ("v_component_of_wind", "v_component_of_wind_100m", "v100", "V"):
        if src in ds.data_vars and "v" not in ds.data_vars:
            rename_map[src] = "v"
            break

    # Vertical velocity omega (Pa/s) -> w
    for src in ("vertical_velocity", "omega", "W"):
        if src in ds.data_vars and "w" not in ds.data_vars:
            rename_map[src] = "w"
            break

    # Optional temperature (K) for hypsometric height refinement
    for src in ("temperature", "T"):
        if src in ds.data_vars and "t" not in ds.data_vars:
            rename_map[src] = "t"
            break

    if rename_map:
        ds = ds.rename(rename_map)

    for coord in ("time", "lat", "lon"):
        if coord not in ds.coords:
            raise KeyError(f"NetCDF missing required coordinate: {coord}")
    for var in ("u", "v"):
        if var not in ds.data_vars:
            raise KeyError(f"NetCDF missing required wind variable: {var} (or u100/v100)")

    is_3d = "level" in ds.coords and "level" in ds["u"].dims and len(ds["level"]) > 1
    sort_dims = ["time", "level", "lat", "lon"] if is_3d else ["time", "lat", "lon"]
    ds = ds.sortby(sort_dims)

    # Convert Pa pressure coordinates (e.g., 100000) to hPa (1000) if needed
    if is_3d and float(ds["level"].max()) > 2000.0:
        ds = ds.assign_coords(level=ds["level"].values / 100.0).sortby("level")

    return ds, is_3d


def _resolve_timestamp(
    ds: xr.Dataset,
    spike_hour: int | str | pd.Timestamp | np.datetime64,
    nc_timezone: str = "UTC",
) -> pd.Timestamp:
    """
    Convert an integer index or timestamp string to a tz-naive pd.Timestamp aligned
    with the NetCDF time axis (`nc_timezone`: typically 'UTC' for ERA5 or 'Asia/Kolkata' for IST).
    """
    times = pd.to_datetime(ds["time"].values)
    if isinstance(spike_hour, (int, np.integer)):
        if spike_hour < 0 or spike_hour >= len(times):
            raise IndexError(f"spike_hour index {spike_hour} out of range [0, {len(times) - 1}].")
        ts = pd.Timestamp(times[spike_hour])
    else:
        ts = pd.Timestamp(spike_hour)

    if ts.tzinfo is not None:
        ts = ts.tz_convert(nc_timezone).tz_localize(None)
    return ts


def _validate_time_window(
    ds: xr.Dataset,
    t_start: pd.Timestamp,
    hours_back: int,
    nc_timezone: str,
) -> None:
    """Verify the full [t_start - hours_back, t_start] window lies inside the NetCDF range."""
    t_min = pd.Timestamp(ds["time"].min().values)
    t_max = pd.Timestamp(ds["time"].max().values)
    t_earliest = t_start - pd.Timedelta(hours=hours_back)

    if t_start > t_max or t_earliest < t_min:
        raise ValueError(
            f"Requested trajectory window [{t_earliest}, {t_start}] falls outside "
            f"NetCDF time range [{t_min}, {t_max}]. "
            f"Currently aligning timezone-aware inputs to nc_timezone={nc_timezone!r}; "
            "pass nc_timezone='Asia/Kolkata' if the NetCDF uses local IST timestamps."
        )


class WindFieldInterpolator:
    """
    Fast 3D (time, lat, lon) or 4D (time, level, lat, lon) linear/trilinear interpolator
    built on scipy.interpolate.RegularGridInterpolator for sub-stepped Petterssen loops.
    """

    def __init__(self, ds: xr.Dataset, is_3d: bool) -> None:
        self.is_3d = is_3d
        self.times = pd.to_datetime(ds["time"].values)
        self.t0 = self.times[0]
        self.t_sec = (self.times - self.t0).total_seconds().to_numpy(dtype=np.float64)
        self.lats = ds["lat"].values.astype(np.float64)
        self.lons = ds["lon"].values.astype(np.float64)

        self.lat_min, self.lat_max = float(self.lats[0]), float(self.lats[-1])
        self.lon_min, self.lon_max = float(self.lons[0]), float(self.lons[-1])
        self.t_min_sec, self.t_max_sec = float(self.t_sec[0]), float(self.t_sec[-1])

        if is_3d:
            self.levels = ds["level"].values.astype(np.float64)
            self.p_min, self.p_max = float(self.levels[0]), float(self.levels[-1])
            grid_axes = (self.t_sec, self.levels, self.lats, self.lons)
            dim_order = ("time", "level", "lat", "lon")
        else:
            self.levels = np.array([], dtype=np.float64)
            self.p_min, self.p_max = PUNE_SURFACE_HPA, PUNE_SURFACE_HPA
            grid_axes = (self.t_sec, self.lats, self.lons)
            dim_order = ("time", "lat", "lon")

        u_arr = ds["u"].transpose(*dim_order).values.astype(np.float64)
        v_arr = ds["v"].transpose(*dim_order).values.astype(np.float64)
        self.u_interp = RegularGridInterpolator(grid_axes, u_arr, method="linear", bounds_error=False)
        self.v_interp = RegularGridInterpolator(grid_axes, v_arr, method="linear", bounds_error=False)

        self.w_interp = None
        if is_3d and "w" in ds.data_vars:
            w_arr = ds["w"].transpose(*dim_order).values.astype(np.float64)
            self.w_interp = RegularGridInterpolator(grid_axes, w_arr, method="linear", bounds_error=False)

        self.t_interp = None
        if "t" in ds.data_vars and set(dim_order).issubset(set(ds["t"].dims)):
            t_arr = ds["t"].transpose(*dim_order).values.astype(np.float64)
            self.t_interp = RegularGridInterpolator(grid_axes, t_arr, method="linear", bounds_error=False)

    def sample(
        self,
        ts_sec: float,
        lat: float,
        lon: float,
        pressure_hpa: float,
    ) -> dict[str, Any]:
        """Interpolate (u [m/s], v [m/s], omega [Pa/s], temp [K]) with safe edge clamping."""
        if ts_sec < self.t_min_sec - 1e-6 or ts_sec > self.t_max_sec + 1e-6:
            raise ValueError("Timestamp lies outside the NetCDF time window.")

        is_oob = not (self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max)
        q_t = float(np.clip(ts_sec, self.t_min_sec, self.t_max_sec))
        q_lat = float(np.clip(lat, self.lat_min, self.lat_max))
        q_lon = float(np.clip(lon, self.lon_min, self.lon_max))

        if self.is_3d:
            q_p = float(np.clip(pressure_hpa, self.p_min, self.p_max))
            pt = np.array([[q_t, q_p, q_lat, q_lon]], dtype=np.float64)
        else:
            pt = np.array([[q_t, q_lat, q_lon]], dtype=np.float64)

        u_val = float(self.u_interp(pt)[0])
        v_val = float(self.v_interp(pt)[0])
        w_val = float(self.w_interp(pt)[0]) if self.w_interp is not None else 0.0
        temp_k = float(self.t_interp(pt)[0]) if self.t_interp is not None else T_STD_K

        if np.isnan(u_val) or np.isnan(v_val):
            raise ValueError(f"Interpolated wind is NaN at lat={lat:.4f}, lon={lon:.4f}.")
        if np.isnan(w_val):
            w_val = 0.0
        if np.isnan(temp_k):
            temp_k = T_STD_K

        return {
            "u": u_val,
            "v": v_val,
            "omega_pa_s": w_val,
            "temp_k": temp_k,
            "out_of_bounds": is_oob,
        }


def displacement_to_latlon_delta(
    lat_deg: float,
    u_ms: float,
    v_ms: float,
    dt_sec: float = DEFAULT_DT_SEC,
    backward: bool = True,
) -> tuple[float, float, float]:
    """Convert horizontal wind (m/s) over dt_sec into (dlat_deg, dlon_deg, dist_m)."""
    sign = -1.0 if backward else 1.0
    dx_m = sign * u_ms * dt_sec
    dy_m = sign * v_ms * dt_sec
    dist_m = float(np.linalg.norm([dx_m, dy_m]))

    dlat_deg = (dy_m / R_EARTH_M) * (180.0 / np.pi)
    cos_lat = float(np.cos(np.deg2rad(lat_deg)))
    if abs(cos_lat) < ZERO_TOL:
        raise ValueError("Latitude too close to pole.")
    dlon_deg = (dx_m / (R_EARTH_M * cos_lat)) * (180.0 / np.pi)
    return dlat_deg, dlon_deg, dist_m


def step_on_sphere(
    lat_deg: float,
    lon_deg: float,
    u_ms: float,
    v_ms: float,
    dt_sec: float = DEFAULT_DT_SEC,
    backward: bool = True,
) -> tuple[float, float, float]:
    """Great-circle spherical rotation step using 3D ECEF unit vectors."""
    sign = -1.0 if backward else 1.0
    dx_m = sign * u_ms * dt_sec
    dy_m = sign * v_ms * dt_sec

    lat_rad, lon_rad = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    xyz = np.array([
        np.cos(lat_rad) * np.cos(lon_rad),
        np.cos(lat_rad) * np.sin(lon_rad),
        np.sin(lat_rad),
    ])
    east = np.array([-np.sin(lon_rad), np.cos(lon_rad), 0.0])
    north = np.array([
        -np.sin(lat_rad) * np.cos(lon_rad),
        -np.sin(lat_rad) * np.sin(lon_rad),
        np.cos(lat_rad),
    ])

    disp_vec = dx_m * east + dy_m * north
    dist_m = float(np.linalg.norm(disp_vec))
    if dist_m <= ZERO_TOL:
        return lat_deg, lon_deg, 0.0

    rot_axis = np.cross(xyz, disp_vec)
    rot_axis /= np.linalg.norm(rot_axis)
    new_xyz = Rotation.from_rotvec(rot_axis * (dist_m / R_EARTH_M)).apply(xyz)

    new_lat = float(np.rad2deg(np.arcsin(np.clip(new_xyz[2], -1.0, 1.0))))
    new_lon = float(np.rad2deg(np.arctan2(new_xyz[1], new_xyz[0])))
    return new_lat, new_lon, dist_m


def _advance_horizontal(
    lat_deg: float,
    lon_deg: float,
    u_ms: float,
    v_ms: float,
    dt_sec: float,
    geometry: Literal["spherical_deg", "great_circle"],
) -> tuple[float, float, float]:
    """Advance parcel horizontally using degree metrics or exact great-circle rotation."""
    if geometry == "great_circle":
        return step_on_sphere(lat_deg, lon_deg, u_ms, v_ms, dt_sec=dt_sec, backward=True)
    dlat, dlon, dist_m = displacement_to_latlon_delta(lat_deg, u_ms, v_ms, dt_sec=dt_sec, backward=True)
    return lat_deg + dlat, lon_deg + dlon, dist_m


def _integrate_single_member(
    interp: WindFieldInterpolator,
    start_lat: float,
    start_lon: float,
    start_time: pd.Timestamp,
    hours_back: int,
    *,
    start_pressure_hpa: float = PUNE_SURFACE_HPA,
    surface_pressure_hpa: float | None = PUNE_SURFACE_HPA,
    dt_sec: float = DEFAULT_DT_SEC,
    method: Literal["petterssen", "euler"] = "petterssen",
    geometry: Literal["spherical_deg", "great_circle"] = "spherical_deg",
    out_of_bounds: Literal["clamp", "stop"] = "clamp",
    wind_noise_frac: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[dict[str, Any]]:
    """
    Core 2D/3D Petterssen Predictor-Corrector backward integration loop with sub-stepping.
    Mixed-unit handling:
      - u, v in m/s -> degrees via Earth radius & cos(lat) (or great-circle rotation)
      - omega in Pa/s -> hPa pressure shift via (-omega * dt / 100.0)
    """
    if dt_sec <= 0 or abs((SECONDS_PER_HOUR / dt_sec) - round(SECONDS_PER_HOUR / dt_sec)) > 1e-6:
        raise ValueError(f"dt_sec ({dt_sec}) must evenly divide 3600 seconds.")
    substeps_per_hour = int(round(SECONDS_PER_HOUR / dt_sec))

    # Clamp upper pressure (lower altitude floor) so parcels do not sink below local terrain
    if interp.is_3d:
        p_upper_limit = (
            min(interp.p_max, max(surface_pressure_hpa, start_pressure_hpa))
            if surface_pressure_hpa is not None
            else interp.p_max
        )
        cur_p = float(np.clip(start_pressure_hpa, interp.p_min, p_upper_limit))
    else:
        p_upper_limit = float(start_pressure_hpa)
        cur_p = float(start_pressure_hpa)

    # Coherent member-level wind bias (±10%) + smaller substep jitter so ensemble spread doesn't cancel
    if wind_noise_frac > 0.0 and rng is not None:
        u_scale = 1.0 + float(rng.uniform(-wind_noise_frac, wind_noise_frac))
        v_scale = 1.0 + float(rng.uniform(-wind_noise_frac, wind_noise_frac))
        jitter_frac = wind_noise_frac * 0.25
    else:
        u_scale, v_scale, jitter_frac = 1.0, 1.0, 0.0

    cur_lat = float(start_lat)
    cur_lon = float(start_lon)
    cur_t_sec = float((start_time - interp.t0).total_seconds())

    w0 = interp.sample(cur_t_sec, cur_lat, cur_lon, cur_p)
    waypoints: list[dict[str, Any]] = [
        {
            "hour_offset": 0,
            "timestamp": start_time.isoformat(),
            "lat": cur_lat,
            "lon": cur_lon,
            "pressure_hpa": cur_p,
            "altitude_m": pressure_to_altitude_m(cur_p, w0["temp_k"]),
            "u100": w0["u"],
            "v100": w0["v"],
            "omega_pa_s": w0["omega_pa_s"],
            "speed_ms": float(np.linalg.norm([w0["u"], w0["v"]])),
            "step_km": 0.0,
            "out_of_bounds": w0["out_of_bounds"],
        }
    ]

    for hour in range(1, hours_back + 1):
        hour_dist_m = 0.0
        stopped_early = False

        for _ in range(substeps_per_hour):
            s0 = interp.sample(cur_t_sec, cur_lat, cur_lon, cur_p)
            if out_of_bounds == "stop" and s0["out_of_bounds"]:
                stopped_early = True
                break

            u0, v0, w0_pa = s0["u"], s0["v"], s0["omega_pa_s"]
            if jitter_frac > 0.0 and rng is not None:
                u0 *= u_scale * (1.0 + float(rng.uniform(-jitter_frac, jitter_frac)))
                v0 *= v_scale * (1.0 + float(rng.uniform(-jitter_frac, jitter_frac)))

            next_t_sec = cur_t_sec - dt_sec

            if method == "euler":
                next_lat, next_lon, dist_m = _advance_horizontal(
                    cur_lat, cur_lon, u0, v0, dt_sec, geometry
                )
                dp_hpa = (-w0_pa * dt_sec) / 100.0 if interp.is_3d else 0.0
                next_p = float(np.clip(cur_p + dp_hpa, interp.p_min, p_upper_limit)) if interp.is_3d else cur_p
            elif method == "petterssen":
                # 1. Predictor step: X_p = X_t - V(X_t, t) * dt
                pred_lat, pred_lon, _ = _advance_horizontal(
                    cur_lat, cur_lon, u0, v0, dt_sec, geometry
                )
                dp_p_hpa = (-w0_pa * dt_sec) / 100.0 if interp.is_3d else 0.0
                pred_p = float(np.clip(cur_p + dp_p_hpa, interp.p_min, p_upper_limit)) if interp.is_3d else cur_p

                # 2. Sample wind at predicted state (X_p, t - dt)
                s1 = interp.sample(next_t_sec, pred_lat, pred_lon, pred_p)
                if out_of_bounds == "stop" and s1["out_of_bounds"]:
                    stopped_early = True
                    break

                u1, v1, w1_pa = s1["u"], s1["v"], s1["omega_pa_s"]
                if jitter_frac > 0.0 and rng is not None:
                    u1 *= u_scale * (1.0 + float(rng.uniform(-jitter_frac, jitter_frac)))
                    v1 *= v_scale * (1.0 + float(rng.uniform(-jitter_frac, jitter_frac)))

                # 3. Corrector step: X_{t-dt} = X_t - 0.5 * [V(X_t, t) + V(X_p, t-dt)] * dt
                u_avg = 0.5 * (u0 + u1)
                v_avg = 0.5 * (v0 + v1)
                w_avg = 0.5 * (w0_pa + w1_pa)

                next_lat, next_lon, dist_m = _advance_horizontal(
                    cur_lat, cur_lon, u_avg, v_avg, dt_sec, geometry
                )
                dp_c_hpa = (-w_avg * dt_sec) / 100.0 if interp.is_3d else 0.0
                next_p = float(np.clip(cur_p + dp_c_hpa, interp.p_min, p_upper_limit)) if interp.is_3d else cur_p
            else:
                raise ValueError(f"Unknown method: {method!r}")

            cur_lat, cur_lon, cur_p, cur_t_sec = next_lat, next_lon, next_p, next_t_sec
            hour_dist_m += dist_m

        if stopped_early:
            break

        end_ts = interp.t0 + pd.Timedelta(seconds=cur_t_sec)
        s_end = interp.sample(cur_t_sec, cur_lat, cur_lon, cur_p)
        waypoints.append(
            {
                "hour_offset": -hour,
                "timestamp": end_ts.isoformat(),
                "lat": cur_lat,
                "lon": cur_lon,
                "pressure_hpa": cur_p,
                "altitude_m": pressure_to_altitude_m(cur_p, s_end["temp_k"]),
                "u100": s_end["u"],
                "v100": s_end["v"],
                "omega_pa_s": s_end["omega_pa_s"],
                "speed_ms": float(np.linalg.norm([s_end["u"], s_end["v"]])),
                "step_km": hour_dist_m / 1000.0,
                "out_of_bounds": s_end["out_of_bounds"],
            }
        )

    return waypoints


def compute_back_trajectory(
    nc_file: str | Path,
    start_lat: float | None = None,
    start_lon: float | None = None,
    spike_hour: int | str | pd.Timestamp | np.datetime64 | None = None,
    hours_back: int = 6,
    *,
    spike_event: Any | None = None,
    start_pressure_hpa: float = PUNE_SURFACE_HPA,
    surface_pressure_hpa: float | None = PUNE_SURFACE_HPA,
    dt_sec: float | None = None,
    substeps_per_hour: int | None = None,
    method: Literal["petterssen", "euler"] = "petterssen",
    geometry: Literal["spherical_deg", "great_circle"] = "spherical_deg",
    out_of_bounds: Literal["clamp", "stop"] = "clamp",
    nc_timezone: str = "UTC",
    **_legacy_kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Compute a single 2D or 3D backward kinematic trajectory.
    Accepts either raw (start_lat, start_lon, spike_hour) OR a SpikeEvent/dict.
    """
    if hours_back < 1:
        raise ValueError("hours_back must be >= 1.")

    if spike_event is not None:
        ev = SpikeEvent.from_input(spike_event)
        start_lat, start_lon, spike_hour = ev.lat, ev.lon, ev.timestamp
        start_pressure_hpa = ev.start_pressure_hpa
    elif start_lat is None or start_lon is None or spike_hour is None:
        raise ValueError("Provide either spike_event OR (start_lat, start_lon, spike_hour).")

    if dt_sec is None:
        dt_sec = (SECONDS_PER_HOUR / substeps_per_hour) if substeps_per_hour else DEFAULT_DT_SEC

    with xr.open_dataset(nc_file) as raw_ds:
        ds, is_3d = _standardize_dataset(raw_ds)
        t_start = _resolve_timestamp(ds, spike_hour, nc_timezone=nc_timezone)
        _validate_time_window(ds, t_start, hours_back, nc_timezone)

        interp = WindFieldInterpolator(ds, is_3d=is_3d)
        return _integrate_single_member(
            interp,
            start_lat,
            start_lon,
            t_start,
            hours_back,
            start_pressure_hpa=start_pressure_hpa,
            surface_pressure_hpa=surface_pressure_hpa,
            dt_sec=dt_sec,
            method=method,
            geometry=geometry,
            out_of_bounds=out_of_bounds,
        )


def _points_to_polygon_geojson(
    lon_lat_points: list[tuple[float, float]],
    min_buffer_deg: float = 0.005,
) -> dict[str, Any]:
    """Build a valid GeoJSON Polygon convex hull (or buffered polygon if collinear/point)."""
    geom = MultiPoint(lon_lat_points).convex_hull
    if geom.geom_type != "Polygon" or geom.area < 1e-10:
        geom = geom.buffer(min_buffer_deg, resolution=8)
    return mapping(geom)


def compute_trajectory_ensemble(
    nc_file: str | Path,
    spike_event: Any,
    hours_back: int = 6,
    *,
    spatial_perturbation_deg: float = 0.02,
    wind_noise_frac: float = 0.10,
    surface_pressure_hpa: float | None = PUNE_SURFACE_HPA,
    dt_sec: float = DEFAULT_DT_SEC,
    method: Literal["petterssen", "euler"] = "petterssen",
    geometry: Literal["spherical_deg", "great_circle"] = "spherical_deg",
    nc_timezone: str = "UTC",
    seed: int = 42,
) -> dict[str, Any]:
    """
    Generate a 9-member trajectory ensemble per SpikeEvent:
      - 1 central unperturbed run
      - 4 horizontally perturbed initial positions (±0.02° lat/lon)
      - 4 wind-field velocity perturbations (coherent ±10% stochastic bias + substep jitter)
    Computes hourly Shapely convex hull polygons and overall corridor envelope.
    """
    if hours_back < 1:
        raise ValueError("hours_back must be >= 1.")

    ev = SpikeEvent.from_input(spike_event)

    member_specs = [
        {"id": "central", "type": "central", "dlat": 0.0, "dlon": 0.0, "noise": 0.0},
        {"id": "pos_north", "type": "spatial_perturbation", "dlat": +spatial_perturbation_deg, "dlon": 0.0, "noise": 0.0},
        {"id": "pos_south", "type": "spatial_perturbation", "dlat": -spatial_perturbation_deg, "dlon": 0.0, "noise": 0.0},
        {"id": "pos_east", "type": "spatial_perturbation", "dlat": 0.0, "dlon": +spatial_perturbation_deg, "noise": 0.0},
        {"id": "pos_west", "type": "spatial_perturbation", "dlat": 0.0, "dlon": -spatial_perturbation_deg, "noise": 0.0},
        {"id": "wind_noise_1", "type": "wind_perturbation", "dlat": 0.0, "dlon": 0.0, "noise": wind_noise_frac},
        {"id": "wind_noise_2", "type": "wind_perturbation", "dlat": 0.0, "dlon": 0.0, "noise": wind_noise_frac},
        {"id": "wind_noise_3", "type": "wind_perturbation", "dlat": 0.0, "dlon": 0.0, "noise": wind_noise_frac},
        {"id": "wind_noise_4", "type": "wind_perturbation", "dlat": 0.0, "dlon": 0.0, "noise": wind_noise_frac},
    ]

    with xr.open_dataset(nc_file) as raw_ds:
        ds, is_3d = _standardize_dataset(raw_ds)
        t_start = _resolve_timestamp(ds, ev.timestamp, nc_timezone=nc_timezone)
        _validate_time_window(ds, t_start, hours_back, nc_timezone)

        interp = WindFieldInterpolator(ds, is_3d=is_3d)
        members: list[dict[str, Any]] = []

        for idx, spec in enumerate(member_specs):
            rng = np.random.default_rng(seed + idx * 101)
            wps = _integrate_single_member(
                interp,
                ev.lat + spec["dlat"],
                ev.lon + spec["dlon"],
                t_start,
                hours_back,
                start_pressure_hpa=ev.start_pressure_hpa,
                surface_pressure_hpa=surface_pressure_hpa,
                dt_sec=dt_sec,
                method=method,
                geometry=geometry,
                wind_noise_frac=spec["noise"],
                rng=rng,
            )
            members.append(
                {
                    "member_id": spec["id"],
                    "perturbation_type": spec["type"],
                    "waypoints": wps,
                }
            )

    # Hourly convex hull polygons across all 9 members (GeoJSON uses [lon, lat])
    hourly_hulls: list[dict[str, Any]] = []
    all_corridor_pts: list[tuple[float, float]] = []

    for h_idx in range(hours_back + 1):
        pts = [(m["waypoints"][h_idx]["lon"], m["waypoints"][h_idx]["lat"]) for m in members]
        all_corridor_pts.extend(pts)
        hourly_hulls.append(
            {
                "hour_offset": -h_idx,
                "timestamp": members[0]["waypoints"][h_idx]["timestamp"],
                "geometry": _points_to_polygon_geojson(pts),
            }
        )

    corridor_envelope = _points_to_polygon_geojson(all_corridor_pts)

    return {
        "spike_event": ev,
        "is_3d": is_3d,
        "dt_sec": dt_sec,
        "hours_back": hours_back,
        "central_trajectory": members[0]["waypoints"],
        "members": members,
        "hourly_hulls": hourly_hulls,
        "corridor_envelope": corridor_envelope,
    }


def export_trajectory_geojson(
    ensemble_result: dict[str, Any],
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Package trajectories, pressure levels, altitudes, and ensemble spread polygons
    into a strict RFC 7946 GeoJSON FeatureCollection for Streamlit dashboard hand-off.
    """
    ev: SpikeEvent = ensemble_result["spike_event"]
    features: list[dict[str, Any]] = []

    # 1. Receptor point (carries run metadata inside feature properties)
    features.append(
        {
            "type": "Feature",
            "properties": {
                "feature_role": "receptor",
                "engine": "AeroSense Phase 2 3D Petterssen Back-Trajectory",
                "is_3d": ensemble_result["is_3d"],
                "dt_sec": ensemble_result["dt_sec"],
                "station": ev.station,
                "timestamp": ev.timestamp,
                "pm25_ug_m3": ev.pm25_ug_m3,
                "start_pressure_hpa": ev.start_pressure_hpa,
            },
            "geometry": {
                "type": "Point",
                "coordinates": [round(ev.lon, 6), round(ev.lat, 6)],
            },
        }
    )

    # 2. Overall transport corridor envelope polygon
    features.append(
        {
            "type": "Feature",
            "properties": {
                "feature_role": "ensemble_corridor",
                "station": ev.station,
                "hours_back": ensemble_result["hours_back"],
                "member_count": len(ensemble_result["members"]),
                "is_3d": ensemble_result["is_3d"],
            },
            "geometry": ensemble_result["corridor_envelope"],
        }
    )

    # 3. Hourly ensemble convex hulls
    for hull in ensemble_result["hourly_hulls"]:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "feature_role": "hourly_spread_hull",
                    "hour_offset": hull["hour_offset"],
                    "timestamp": hull["timestamp"],
                },
                "geometry": hull["geometry"],
            }
        )

    # 4. All 9 member LineStrings (central + 8 perturbations)
    for member in ensemble_result["members"]:
        wps = member["waypoints"]
        coords = [
            [round(w["lon"], 6), round(w["lat"], 6), round(w["altitude_m"], 1)]
            for w in wps
        ]
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "feature_role": "central_trajectory"
                    if member["member_id"] == "central"
                    else "ensemble_member",
                    "member_id": member["member_id"],
                    "perturbation_type": member["perturbation_type"],
                    "timestamps": [w["timestamp"] for w in wps],
                    "hour_offsets": [w["hour_offset"] for w in wps],
                    "pressure_hpa": [round(w["pressure_hpa"], 2) for w in wps],
                    "altitude_m": [round(w["altitude_m"], 1) for w in wps],
                    "speed_ms": [round(w["speed_ms"], 2) for w in wps],
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": coords,
                },
            }
        )

    geojson_obj = {
        "type": "FeatureCollection",
        "features": features,
    }

    if output_path is not None:
        out_path = Path(output_path)
        os.makedirs(out_path.parent if str(out_path.parent) else ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(geojson_obj, f, indent=2)

    return geojson_obj


def plot_back_trajectory(
    trajectory: list[dict[str, Any]],
    output_path: str | Path = "data/trajectory_path.png",
    *,
    station_name: str = "Pune Monitoring Station",
    pm25_spike: float | None = None,
    ensemble_result: dict[str, Any] | None = None,
    grid_bounds: tuple[float, float, float, float] | None = None,
    comparison_trajectory: list[dict[str, Any]] | None = None,
    comparison_label: str = "Euler (1st-order)",
    **_legacy_kwargs: Any,
) -> Path:
    """Plot central back-trajectory with optional 9-member ensemble spread and Phase 1 overlays."""
    if not trajectory:
        raise ValueError("trajectory list is empty.")

    out_path = Path(output_path)
    os.makedirs(out_path.parent if str(out_path.parent) else ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)

    # Optional Phase 1 NetCDF domain box
    if grid_bounds is not None:
        lat_min, lat_max, lon_min, lon_max = grid_bounds
        rect = patches.Rectangle(
            (lon_min, lat_min),
            lon_max - lon_min,
            lat_max - lat_min,
            linewidth=1.2,
            edgecolor="#6b7280",
            facecolor="#e5e7eb",
            alpha=0.2,
            linestyle="--",
            label="NetCDF Wind Grid",
            zorder=1,
        )
        ax.add_patch(rect)

    # Optional Phase 2 ensemble corridor and member paths
    if ensemble_result is not None:
        env = ensemble_result["corridor_envelope"]
        if env["type"] == "Polygon":
            poly_xy = env["coordinates"][0]
            patch = patches.Polygon(
                poly_xy,
                closed=True,
                facecolor="#93c5fd",
                edgecolor="#3b82f6",
                alpha=0.22,
                linestyle="--",
                label="9-Member Uncertainty Corridor",
                zorder=1,
            )
            ax.add_patch(patch)

        for m in ensemble_result["members"][1:]:
            m_lons = [w["lon"] for w in m["waypoints"]]
            m_lats = [w["lat"] for w in m["waypoints"]]
            ax.plot(m_lons, m_lats, color="#60a5fa", linewidth=1.0, alpha=0.65, zorder=2)

    # Optional Phase 1 comparison curve (e.g., Euler vs. Petterssen)
    if comparison_trajectory:
        c_lats = [w["lat"] for w in comparison_trajectory]
        c_lons = [w["lon"] for w in comparison_trajectory]
        ax.plot(
            c_lons,
            c_lats,
            color="#f59e0b",
            linestyle=":",
            linewidth=2.0,
            marker="s",
            markersize=4,
            label=comparison_label,
            zorder=2,
        )

    lats = [w["lat"] for w in trajectory]
    lons = [w["lon"] for w in trajectory]

    ax.plot(lons, lats, color="#1d4ed8", linewidth=2.5, label="Central Petterssen Path", zorder=3)
    ax.scatter(
        lons[0],
        lats[0],
        s=190,
        marker="*",
        color="#dc2626",
        edgecolor="black",
        label=f"Receptor (t=0h): {station_name}",
        zorder=5,
    )
    ax.scatter(
        lons[-1],
        lats[-1],
        s=110,
        marker="^",
        color="#16a34a",
        edgecolor="black",
        label=f"Upwind Origin (t={trajectory[-1]['hour_offset']}h)",
        zorder=5,
    )

    for idx, pt in enumerate(trajectory):
        if "pressure_hpa" in pt and "altitude_m" in pt:
            label = (
                f"t={pt['hour_offset']}h | {pt['pressure_hpa']:.0f} hPa ({pt['altitude_m']:.0f} m MSL)\n"
                f"{pt['lat']:.3f}°N, {pt['lon']:.3f}°E"
            )
        else:
            label = f"t={pt['hour_offset']}h\n{pt['lat']:.3f}°N, {pt['lon']:.3f}°E"
        dx = 10 if idx % 2 == 0 else -145
        dy = 8 if idx % 2 == 0 else -24
        ax.annotate(
            label,
            xy=(pt["lon"], pt["lat"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7),
            zorder=6,
        )

    ax.set_aspect(1.0 / np.cos(np.deg2rad(float(np.mean(lats)))))
    title = f"AeroSense Phase 2 3D Back-Trajectory & Ensemble — {station_name}"
    if pm25_spike is not None:
        title += f"\nPM2.5 Spike: {pm25_spike:.1f} µg/m³ | Arrival: {trajectory[0]['timestamp']}"
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def create_synthetic_era5_3d_nc(path: str | Path) -> Path:
    """Build a synthetic 3D ERA5 NetCDF (1000, 925, 850, 700 hPa) for standalone verification."""
    out = Path(path)
    os.makedirs(out.parent if str(out.parent) else ".", exist_ok=True)
    times = pd.date_range("2026-12-07T06:00:00", periods=13, freq="1h")
    levels = np.array([1000.0, 925.0, 850.0, 700.0])  # Standard ERA5 pressure levels (hPa)
    lats = np.linspace(17.0, 20.0, 7)
    lons = np.linspace(72.5, 75.5, 7)

    shape = (len(times), len(levels), len(lats), len(lons))
    u = np.zeros(shape, dtype=np.float64)
    v = np.zeros(shape, dtype=np.float64)
    w = np.zeros(shape, dtype=np.float64)  # omega = dp/dt in Pa/s

    for ti in range(len(times)):
        angle = np.deg2rad(25.0 + 6.0 * ti)
        for pi, p_hpa in enumerate(levels):
            speed = 4.0 + (1000.0 - p_hpa) * 0.012
            u[ti, pi, :, :] = speed * np.cos(angle)
            v[ti, pi, :, :] = speed * np.sin(angle)
            w[ti, pi, :, :] = -0.15 + 0.02 * ti

    ds = xr.Dataset(
        data_vars={
            "u": (("time", "pressure_level", "latitude", "longitude"), u, {"units": "m s-1"}),
            "v": (("time", "pressure_level", "latitude", "longitude"), v, {"units": "m s-1"}),
            "w": (("time", "pressure_level", "latitude", "longitude"), w, {"units": "Pa s-1"}),
        },
        coords={
            "time": times,
            "pressure_level": levels,
            "latitude": lats,
            "longitude": lons,
        },
    )
    ds.to_netcdf(out)
    return out


if __name__ == "__main__":
    nc_3d = create_synthetic_era5_3d_nc("data/test_era5_3d_pune.nc")
    sample_spike = SpikeEvent(
        station="Shivajinagar, Pune",
        lat=18.5204,
        lon=73.8567,
        timestamp="2026-12-07T18:00:00",
        pm25_ug_m3=186.4,
        start_pressure_hpa=PUNE_SURFACE_HPA,
    )
    ens = compute_trajectory_ensemble(nc_3d, sample_spike, hours_back=6, dt_sec=300.0)
    geojson = export_trajectory_geojson(ens, output_path="data/trajectory_ensemble.geojson")
    png_path = plot_back_trajectory(
        ens["central_trajectory"],
        output_path="data/trajectory_path.png",
        station_name=sample_spike.station,
        pm25_spike=sample_spike.pm25_ug_m3,
        ensemble_result=ens,
    )

    # Confirm wind-perturbed members actually fan out around the central path
    c_end = ens["central_trajectory"][-1]
    wind_ends = [m["waypoints"][-1] for m in ens["members"] if m["perturbation_type"] == "wind_perturbation"]
    max_wind_spread_deg = max(
        float(np.hypot(w["lat"] - c_end["lat"], w["lon"] - c_end["lon"])) for w in wind_ends
    )

    print(
        f"[OK] 3D Ensemble: {len(ens['members'])} members, {len(geojson['features'])} GeoJSON features, "
        f"max wind-member spread at t=-6h: {max_wind_spread_deg * 111.2:.1f} km"
    )
    for wp in ens["central_trajectory"]:
        print(
            f"  t={wp['hour_offset']:+2d}h | lat={wp['lat']:.4f}, lon={wp['lon']:.4f} | "
            f"p={wp['pressure_hpa']:.1f} hPa ({wp['altitude_m']:.0f} m MSL) | step={wp['step_km']:.2f} km"
        )
    print(f"[OK] Saved GeoJSON -> data/trajectory_ensemble.geojson & Plot -> {png_path}")