"""
AeroSense — Localized Urban AQI Predictor
Kinematic Lagrangian Back-Trajectory Engine (Phase 1 Deliverable)

Traces the historical upwind path of an air parcel arriving at a contaminated
monitoring station using 100 m horizontal wind components (u100, v100) from a
3D spatiotemporal NetCDF grid (time, lat, lon).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import xarray as xr

R_EARTH_M = 6_371_000.0  # Mean Earth radius in meters
SECONDS_PER_HOUR = 3600.0
ZERO_TOL = 1e-12


def _standardize_dataset(ds: xr.Dataset) -> xr.Dataset:
    """Normalize common coordinate/variable aliases and sort ascending."""
    rename_map: dict[str, str] = {}

    if "latitude" in ds.coords and "lat" not in ds.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in ds.coords and "lon" not in ds.coords:
        rename_map["longitude"] = "lon"
    if "valid_time" in ds.coords and "time" not in ds.coords:
        rename_map["valid_time"] = "time"

    # Common Open-Meteo / CAMS variable aliases
    if "u_component_of_wind_100m" in ds.data_vars and "u100" not in ds.data_vars:
        rename_map["u_component_of_wind_100m"] = "u100"
    if "v_component_of_wind_100m" in ds.data_vars and "v100" not in ds.data_vars:
        rename_map["v_component_of_wind_100m"] = "v100"

    if rename_map:
        ds = ds.rename(rename_map)

    required_coords = {"time", "lat", "lon"}
    missing_coords = required_coords - set(ds.coords)
    if missing_coords:
        raise KeyError(f"NetCDF missing required coordinates: {sorted(missing_coords)}")

    required_vars = {"u100", "v100"}
    missing_vars = required_vars - set(ds.data_vars)
    if missing_vars:
        raise KeyError(f"NetCDF missing required wind variables: {sorted(missing_vars)}")

    # Ensure strictly ascending order for xarray bilinear/linear interpolation
    return ds.sortby(["time", "lat", "lon"])


def _resolve_timestamp(ds: xr.Dataset, spike_hour: int | str | pd.Timestamp | np.datetime64) -> pd.Timestamp:
    """Convert spike_hour (integer index or timestamp-like) to a tz-naive pd.Timestamp."""
    times = pd.to_datetime(ds["time"].values)
    if isinstance(spike_hour, (int, np.integer)):
        if spike_hour < 0 or spike_hour >= len(times):
            raise IndexError(f"spike_hour index {spike_hour} out of range [0, {len(times) - 1}].")
        ts = pd.Timestamp(times[spike_hour])
    else:
        ts = pd.Timestamp(spike_hour)

    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def extract_wind(
    ds: xr.Dataset,
    lat: float,
    lon: float,
    timestamp: pd.Timestamp,
    out_of_bounds: Literal["clamp", "stop", "extrapolate"] = "clamp",
) -> dict[str, Any]:
    """
    Step 1: Bilinear spatial (+ linear temporal) interpolation of u100 and v100.
    Also extracts boundary layer height (blh) if present in Anant's dataset.
    """
    lat_min, lat_max = float(ds["lat"].min()), float(ds["lat"].max())
    lon_min, lon_max = float(ds["lon"].min()), float(ds["lon"].max())
    t_min = pd.Timestamp(ds["time"].min().values)
    t_max = pd.Timestamp(ds["time"].max().values)

    if timestamp < t_min or timestamp > t_max:
        raise ValueError(
            f"Requested timestamp {timestamp} lies outside NetCDF time range [{t_min}, {t_max}]."
        )

    is_oob = not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max)
    q_lat, q_lon = lat, lon
    interp_kwargs: dict[str, Any] = {}

    if is_oob:
        if out_of_bounds == "clamp":
            q_lat = float(np.clip(lat, lat_min, lat_max))
            q_lon = float(np.clip(lon, lon_min, lon_max))
        elif out_of_bounds == "extrapolate":
            interp_kwargs = {"fill_value": "extrapolate"}
        elif out_of_bounds == "stop":
            return {"u100": np.nan, "v100": np.nan, "blh": None, "out_of_bounds": True}

    sample = ds.interp(
        lat=q_lat,
        lon=q_lon,
        time=np.datetime64(timestamp.to_datetime64()),
        method="linear",
        kwargs=interp_kwargs if interp_kwargs else None,
    )

    u_val = float(sample["u100"].values)
    v_val = float(sample["v100"].values)
    if np.isnan(u_val) or np.isnan(v_val):
        raise ValueError(
            f"Interpolated wind is NaN at lat={lat:.5f}, lon={lon:.5f}, time={timestamp}."
        )

    blh_val = None
    for blh_key in ("blh", "boundary_layer_height"):
        if blh_key in ds.data_vars:
            raw_blh = float(sample[blh_key].values)
            blh_val = None if np.isnan(raw_blh) else raw_blh
            break

    return {
        "u100": u_val,
        "v100": v_val,
        "blh": blh_val,
        "out_of_bounds": is_oob,
    }


def displacement_to_latlon_delta(
    lat_deg: float,
    u_ms: float,
    v_ms: float,
    dt_sec: float = SECONDS_PER_HOUR,
    backward: bool = True,
) -> tuple[float, float, float]:
    """
    Convert horizontal wind (u, v in m/s) over dt_sec into (dlat_deg, dlon_deg, dist_m)
    using spherical Earth radius metrics and cos(lat) meridional convergence correction.
    """
    sign = -1.0 if backward else 1.0
    dx_m = sign * u_ms * dt_sec
    dy_m = sign * v_ms * dt_sec
    dist_m = float(np.linalg.norm([dx_m, dy_m]))

    dlat_deg = (dy_m / R_EARTH_M) * (180.0 / np.pi)
    cos_lat = float(np.cos(np.deg2rad(lat_deg)))
    if abs(cos_lat) < ZERO_TOL:
        raise ValueError("Latitude too close to geographic pole for degree-metric step.")
    dlon_deg = (dx_m / (R_EARTH_M * cos_lat)) * (180.0 / np.pi)
    return dlat_deg, dlon_deg, dist_m


def step_on_sphere(
    lat_deg: float,
    lon_deg: float,
    u_ms: float,
    v_ms: float,
    dt_sec: float = SECONDS_PER_HOUR,
    backward: bool = True,
) -> tuple[float, float, float]:
    """
    Great-circle rotation step using 3D ECEF unit vectors (fixed version of PDF snippet:
    uses np.clip(..., -1.0, 1.0) and ZERO_TOL division-by-zero guard).
    """
    from scipy.spatial.transform import Rotation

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
    angle_rad = dist_m / R_EARTH_M

    new_xyz = Rotation.from_rotvec(rot_axis * angle_rad).apply(xyz)
    new_lat = float(np.rad2deg(np.arcsin(np.clip(new_xyz[2], -1.0, 1.0))))
    new_lon = float(np.rad2deg(np.arctan2(new_xyz[1], new_xyz[0])))
    return new_lat, new_lon, dist_m


def _advance_position(
    lat_deg: float,
    lon_deg: float,
    u_ms: float,
    v_ms: float,
    dt_sec: float,
    geometry: Literal["spherical_deg", "great_circle"],
) -> tuple[float, float, float]:
    """Apply a single backward displacement step in the selected spherical geometry."""
    if geometry == "great_circle":
        return step_on_sphere(lat_deg, lon_deg, u_ms, v_ms, dt_sec=dt_sec, backward=True)
    dlat, dlon, dist_m = displacement_to_latlon_delta(
        lat_deg, u_ms, v_ms, dt_sec=dt_sec, backward=True
    )
    return lat_deg + dlat, lon_deg + dlon, dist_m


def _estimate_grid_spacing_m(ds: xr.Dataset, ref_lat_deg: float) -> float:
    """Estimate minimum horizontal grid spacing (meters) for CFL diagnostics."""
    dlat = float(np.min(np.diff(ds["lat"].values))) if len(ds["lat"]) > 1 else np.inf
    dlon = float(np.min(np.diff(ds["lon"].values))) if len(ds["lon"]) > 1 else np.inf
    dy_m = np.deg2rad(dlat) * R_EARTH_M
    dx_m = np.deg2rad(dlon) * R_EARTH_M * np.cos(np.deg2rad(ref_lat_deg))
    return float(min(dx_m, dy_m))


def compute_back_trajectory(
    nc_file: str | Path,
    start_lat: float,
    start_lon: float,
    spike_hour: int | str | pd.Timestamp | np.datetime64,
    hours_back: int = 6,
    *,
    method: Literal["petterssen", "euler"] = "petterssen",
    geometry: Literal["spherical_deg", "great_circle"] = "spherical_deg",
    substeps_per_hour: int = 1,
    out_of_bounds: Literal["clamp", "stop", "extrapolate"] = "clamp",
) -> list[dict[str, Any]]:
    """
    Compute hourly backward kinematic trajectory waypoints from a PM2.5 spike location.

    Parameters
    ----------
    nc_file : str or Path
        Path to NetCDF file containing (time, lat, lon) wind grids u100 and v100 (m/s).
    start_lat, start_lon : float
        Contaminated monitoring station coordinates in decimal degrees.
    spike_hour : int, str, pd.Timestamp, or np.datetime64
        Target spike timestamp (e.g., "2026-12-07T18:00:00") or integer index into time dim.
    hours_back : int, default 6
        Number of hours to step backward in time.
    method : {"petterssen", "euler"}, default "petterssen"
        "petterssen" = 2nd-order Backward Predictor-Corrector (HYSPLIT-style).
        "euler"      = 1st-order Backward Euler step.
    geometry : {"spherical_deg", "great_circle"}, default "spherical_deg"
        "spherical_deg" uses Earth radius + cos(lat) degree metrics.
        "great_circle"  uses 3D ECEF unit-sphere Rotation.
    substeps_per_hour : int, default 1
        Internal integration sub-steps per hour (increase if CFL > 1).
    out_of_bounds : {"clamp", "stop", "extrapolate"}, default "clamp"
        Behavior if the parcel exits the 3x3 NetCDF spatial domain.

    Returns
    -------
    list of dict
        Hourly waypoints from hour_offset=0 (spike arrival) to -hours_back (upwind origin).
    """
    if hours_back < 1:
        raise ValueError("hours_back must be >= 1.")
    if substeps_per_hour < 1:
        raise ValueError("substeps_per_hour must be >= 1.")

    dt_sec = SECONDS_PER_HOUR / substeps_per_hour

    with xr.open_dataset(nc_file) as raw_ds:
        ds = _standardize_dataset(raw_ds)
        t_start = _resolve_timestamp(ds, spike_hour)
        t_earliest_needed = t_start - pd.Timedelta(hours=hours_back)
        t_min = pd.Timestamp(ds["time"].min().values)

        if t_earliest_needed < t_min:
            available_hours = (t_start - t_min).total_seconds() / SECONDS_PER_HOUR
            raise ValueError(
                f"Cannot backtrack {hours_back}h from {t_start}: NetCDF starts at {t_min} "
                f"(only {available_hours:.2f}h available)."
            )

        grid_spacing_m = _estimate_grid_spacing_m(ds, start_lat)
        cur_lat, cur_lon, cur_time = float(start_lat), float(start_lon), t_start

        w0 = extract_wind(ds, cur_lat, cur_lon, cur_time, out_of_bounds=out_of_bounds)
        speed0 = float(np.linalg.norm([w0["u100"], w0["v100"]]))

        waypoints: list[dict[str, Any]] = [
            {
                "hour_offset": 0,
                "timestamp": cur_time.isoformat(),
                "lat": cur_lat,
                "lon": cur_lon,
                "u100": w0["u100"],
                "v100": w0["v100"],
                "speed_ms": speed0,
                "step_km": 0.0,
                "blh_m": w0["blh"],
                "out_of_bounds": w0["out_of_bounds"],
            }
        ]

        oob_warned = False
        cfl_warned = False

        for hour in range(1, hours_back + 1):
            hour_dist_m = 0.0
            stopped_early = False

            for _ in range(substeps_per_hour):
                w_now = extract_wind(ds, cur_lat, cur_lon, cur_time, out_of_bounds=out_of_bounds)
                if out_of_bounds == "stop" and w_now["out_of_bounds"]:
                    stopped_early = True
                    break

                u_now, v_now = w_now["u100"], w_now["v100"]
                speed_now = float(np.linalg.norm([u_now, v_now]))

                # CFL condition diagnostic: dt <= dx_grid / max||u||
                if np.isfinite(grid_spacing_m) and grid_spacing_m > 0:
                    cfl = (speed_now * dt_sec) / grid_spacing_m
                    if cfl > 1.0 and not cfl_warned:
                        warnings.warn(
                            f"CFL={cfl:.2f} (> 1.0): parcel travels {speed_now * dt_sec / 1000:.1f} km "
                            f"per step across ~{grid_spacing_m / 1000:.1f} km grid spacing. "
                            "Consider increasing substeps_per_hour.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        cfl_warned = True

                next_time = cur_time - pd.Timedelta(seconds=dt_sec)

                if method == "euler":
                    next_lat, next_lon, step_m = _advance_position(
                        cur_lat, cur_lon, u_now, v_now, dt_sec, geometry
                    )
                elif method == "petterssen":
                    # 1. Predictor step (first upwind guess X*)
                    pred_lat, pred_lon, _ = _advance_position(
                        cur_lat, cur_lon, u_now, v_now, dt_sec, geometry
                    )
                    w_pred = extract_wind(
                        ds, pred_lat, pred_lon, next_time, out_of_bounds=out_of_bounds
                    )
                    if out_of_bounds == "stop" and w_pred["out_of_bounds"]:
                        stopped_early = True
                        break
                    # 2. Corrector step (average start and predicted endpoint wind)
                    u_avg = 0.5 * (u_now + w_pred["u100"])
                    v_avg = 0.5 * (v_now + w_pred["v100"])
                    next_lat, next_lon, step_m = _advance_position(
                        cur_lat, cur_lon, u_avg, v_avg, dt_sec, geometry
                    )
                else:
                    raise ValueError(f"Unknown integration method: {method!r}")

                cur_lat, cur_lon, cur_time = next_lat, next_lon, next_time
                hour_dist_m += step_m

            if stopped_early:
                warnings.warn(
                    f"Trajectory exited NetCDF spatial grid before t=-{hour}h; stopping early.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break

            w_end = extract_wind(ds, cur_lat, cur_lon, cur_time, out_of_bounds=out_of_bounds)
            if w_end["out_of_bounds"] and not oob_warned:
                warnings.warn(
                    f"Parcel exited NetCDF spatial bounds at t=-{hour}h "
                    f"({cur_lat:.4f}N, {cur_lon:.4f}E); using out_of_bounds={out_of_bounds!r}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                oob_warned = True

            waypoints.append(
                {
                    "hour_offset": -hour,
                    "timestamp": cur_time.isoformat(),
                    "lat": cur_lat,
                    "lon": cur_lon,
                    "u100": w_end["u100"],
                    "v100": w_end["v100"],
                    "speed_ms": float(np.linalg.norm([w_end["u100"], w_end["v100"]])),
                    "step_km": hour_dist_m / 1000.0,
                    "blh_m": w_end["blh"],
                    "out_of_bounds": w_end["out_of_bounds"],
                }
            )

    return waypoints


def plot_back_trajectory(
    trajectory: list[dict[str, Any]],
    output_path: str | Path = "data/trajectory_path.png",
    *,
    station_name: str = "Pune Monitoring Station",
    pm25_spike: float | None = None,
    grid_bounds: tuple[float, float, float, float] | None = None,
    comparison_trajectory: list[dict[str, Any]] | None = None,
    comparison_label: str = "Euler (1st-order)",
) -> Path:
    """
    Step 3: Plot backward trajectory waypoints and save to PNG.

    Parameters
    ----------
    trajectory : list of dict
        Output from compute_back_trajectory(...).
    output_path : str or Path
        Destination image path (default: data/trajectory_path.png).
    grid_bounds : tuple (lat_min, lat_max, lon_min, lon_max), optional
        Draws a dashed rectangle for Anant's 3x3 NetCDF domain.
    comparison_trajectory : list of dict, optional
        Overlays a second trajectory (e.g., Euler vs. Petterssen).
    """
    if not trajectory:
        raise ValueError("trajectory list is empty.")

    out_path = Path(output_path)
    os.makedirs(out_path.parent if str(out_path.parent) else ".", exist_ok=True)

    lats = [pt["lat"] for pt in trajectory]
    lons = [pt["lon"] for pt in trajectory]

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)

    # Optional NetCDF 3x3 domain overlay
    if grid_bounds is not None:
        lat_min, lat_max, lon_min, lon_max = grid_bounds
        rect = patches.Rectangle(
            (lon_min, lat_min),
            lon_max - lon_min,
            lat_max - lat_min,
            linewidth=1.3,
            edgecolor="#6b7280",
            facecolor="#e5e7eb",
            alpha=0.25,
            linestyle="--",
            label="NetCDF 3x3 Wind Grid",
            zorder=1,
        )
        ax.add_patch(rect)

    # Optional comparison trajectory (e.g., Euler vs. Petterssen)
    if comparison_trajectory:
        c_lats = [pt["lat"] for pt in comparison_trajectory]
        c_lons = [pt["lon"] for pt in comparison_trajectory]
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

    # Main trajectory polyline
    ax.plot(
        lons,
        lats,
        color="#1d4ed8",
        linewidth=2.4,
        label="Back-Trajectory Path (Airflow → Sensor)",
        zorder=3,
    )

    # Directional arrows showing actual physical air movement toward the sensor
    for i in range(len(trajectory) - 1):
        lon_upwind, lat_upwind = lons[i + 1], lats[i + 1]
        lon_downwind, lat_downwind = lons[i], lats[i]
        ax.annotate(
            "",
            xy=(lon_downwind, lat_downwind),
            xytext=(lon_upwind, lat_upwind),
            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.6, shrinkA=6, shrinkB=6),
            zorder=3,
        )

    # Intermediate hourly waypoints (color OOB waypoints differently)
    for pt in trajectory[1:-1]:
        color = "#9333ea" if pt["out_of_bounds"] else "#2563eb"
        ax.scatter(pt["lon"], pt["lat"], s=45, color=color, edgecolor="white", zorder=4)

    # Start marker (Contaminated sensor at t = 0h)
    ax.scatter(
        lons[0],
        lats[0],
        s=190,
        marker="*",
        color="#dc2626",
        edgecolor="black",
        linewidth=0.8,
        label=f"Spike Sensor (t=0h): {station_name}",
        zorder=5,
    )

    # End marker (Estimated upwind origin at t = -Nh)
    end_h = trajectory[-1]["hour_offset"]
    ax.scatter(
        lons[-1],
        lats[-1],
        s=110,
        marker="^",
        color="#16a34a",
        edgecolor="black",
        linewidth=0.8,
        label=f"Upwind Origin (t={end_h}h)",
        zorder=5,
    )

    # Hourly waypoint labels with alternating offsets to avoid collisions
    for idx, pt in enumerate(trajectory):
        ts_short = pd.Timestamp(pt["timestamp"]).strftime("%H:%M")
        oob_tag = " [OOB]" if pt["out_of_bounds"] else ""
        label_text = (
            f"t={pt['hour_offset']}h ({ts_short})\n"
            f"{pt['lat']:.3f}°N, {pt['lon']:.3f}°E | {pt['speed_ms']:.1f} m/s{oob_tag}"
        )
        dx_off = 10 if idx % 2 == 0 else -115
        dy_off = 10 if idx % 2 == 0 else -26
        ax.annotate(
            label_text,
            xy=(pt["lon"], pt["lat"]),
            xytext=(dx_off, dy_off),
            textcoords="offset points",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7),
            zorder=6,
        )

    # Preserve physical N-S / E-W aspect ratio at Pune's latitude
    mean_lat = float(np.mean(lats))
    ax.set_aspect(1.0 / np.cos(np.deg2rad(mean_lat)))

    # Add comfortable map padding
    lat_span = max(max(lats) - min(lats), 0.08)
    lon_span = max(max(lons) - min(lons), 0.08)
    ax.set_xlim(min(lons) - 0.25 * lon_span, max(lons) + 0.25 * lon_span)
    ax.set_ylim(min(lats) - 0.25 * lat_span, max(lats) + 0.25 * lat_span)

    title = f"AeroSense {abs(end_h)}-Hour Kinematic Back-Trajectory — {station_name}"
    if pm25_spike is not None:
        title += f"\nDetected PM2.5 Spike: {pm25_spike:.1f} µg/m³ | Arrival: {trajectory[0]['timestamp']}"
    else:
        title += f"\nSpike Arrival: {trajectory[0]['timestamp']}"

    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Longitude (°E)", fontsize=10)
    ax.set_ylabel("Latitude (°N)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Self-Verification & Synthetic Test Runner
# ---------------------------------------------------------------------------

def _create_synthetic_pune_nc(path: Path, curved: bool = False) -> tuple[float, float, float, float]:
    """Create a 3x3 Pune NetCDF grid for standalone testing before Anant's file is connected."""
    os.makedirs(path.parent, exist_ok=True)
    times = pd.date_range("2026-12-07T06:00:00", periods=13, freq="1h")  # 06:00 to 18:00
    # Wide 3x3 grid covering Pune metro + surrounding upwind corridor
    lats = np.array([17.5, 18.5, 19.5])
    lons = np.array([72.8, 73.8, 74.8])

    shape = (len(times), len(lats), len(lons))
    if not curved:
        # Uniform 5.0 m/s wind blowing toward NE (u=4.0 E, v=3.0 N -> came from SW)
        u100 = np.full(shape, 4.0, dtype=np.float64)
        v100 = np.full(shape, 3.0, dtype=np.float64)
    else:
        # Realistic rotating/shearing Pune wind field for Euler vs Petterssen demo
        u100 = np.zeros(shape, dtype=np.float64)
        v100 = np.zeros(shape, dtype=np.float64)
        for ti in range(len(times)):
            angle = np.deg2rad(20.0 + 10.0 * ti)  # Veering wind over time
            speed = 4.5 + 0.25 * (ti - 6)
            for li, lat in enumerate(lats):
                for lj, lon in enumerate(lons):
                    shear = 0.4 * (lat - 18.5) - 0.3 * (lon - 73.8)
                    u100[ti, li, lj] = (speed + shear) * np.cos(angle)
                    v100[ti, li, lj] = (speed - shear) * np.sin(angle)

    blh = np.full(shape, 850.0, dtype=np.float64)
    ds = xr.Dataset(
        data_vars={
            "u100": (("time", "lat", "lon"), u100, {"units": "m s-1"}),
            "v100": (("time", "lat", "lon"), v100, {"units": "m s-1"}),
            "blh": (("time", "lat", "lon"), blh, {"units": "m"}),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )
    ds.to_netcdf(path)
    return float(lats.min()), float(lats.max()), float(lons.min()), float(lons.max())


if __name__ == "__main__":
    start_lat, start_lon = 18.5204, 73.8567  # Pune (Shivajinagar test point)
    spike_ts = "2026-12-07T18:00:00"

    # 1) Analytical check with uniform wind (u=4.0 m/s, v=3.0 m/s -> 18.0 km SW per hour)
    uniform_nc = Path("data/test_uniform_pune.nc")
    _create_synthetic_pune_nc(uniform_nc, curved=False)
    traj_uniform = compute_back_trajectory(
        uniform_nc, start_lat, start_lon, spike_ts, hours_back=6, method="petterssen"
    )
    p1 = traj_uniform[1]
    assert abs(p1["lat"] - 18.423273) < 1e-4, f"Unexpected t=-1h lat: {p1['lat']}"
    assert abs(p1["lon"] - 73.720125) < 1e-4, f"Unexpected t=-1h lon: {p1['lon']}"
    assert abs(p1["step_km"] - 18.0) < 1e-6, f"Unexpected step_km: {p1['step_km']}"

    # Cross-check degree-metric step against great-circle Rotation step
    traj_gc = compute_back_trajectory(
        uniform_nc, start_lat, start_lon, spike_ts, hours_back=1, geometry="great_circle"
    )
    assert abs(traj_gc[1]["lat"] - p1["lat"]) < 1e-4
    assert abs(traj_gc[1]["lon"] - p1["lon"]) < 1e-4
    print("[PASS] Uniform-wind analytical check & great-circle cross-check passed.")

    # 2) Curved time-varying wind test -> generates deliverable PNG
    curved_nc = Path("data/test_curved_pune.nc")
    bounds = _create_synthetic_pune_nc(curved_nc, curved=True)

    traj_petterssen = compute_back_trajectory(
        curved_nc, start_lat, start_lon, spike_ts, hours_back=6, method="petterssen"
    )
    traj_euler = compute_back_trajectory(
        curved_nc, start_lat, start_lon, spike_ts, hours_back=6, method="euler"
    )

    print("\n6-Hour Backward Trajectory (Petterssen Predictor-Corrector):")
    for wp in traj_petterssen:
        print(
            f"  t={wp['hour_offset']:+2d}h | {wp['timestamp']} | "
            f"lat={wp['lat']:.5f}°N, lon={wp['lon']:.5f}°E | "
            f"u={wp['u100']:+.2f}, v={wp['v100']:+.2f} m/s | step={wp['step_km']:.2f} km"
        )

    saved = plot_back_trajectory(
        traj_petterssen,
        output_path="data/trajectory_path.png",
        station_name="Shivajinagar, Pune",
        pm25_spike=186.4,
        grid_bounds=bounds,
        comparison_trajectory=traj_euler,
        comparison_label="Euler (1st-order comparison)",
    )
    print(f"\n[OK] Saved visualization to: {saved}")