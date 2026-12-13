"""
AeroSense Phase 2 — NOAA HYSPLIT Comparative Benchmark (benchmarks/hysplit_eval.py)

Parses standard NOAA HYSPLIT ASCII `tdump` files (fixed-width structure),
aligns hourly waypoints with AeroSense trajectories, and computes:
  - Timestep-by-timestep Haversine separation error (km)
  - Per-episode and overall MAE (km) and RMSE (km) across 6 Pune episodes
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Allow running directly via `python benchmarks/hysplit_eval.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

R_EARTH_KM = 6371.0

# 6 Pune spike episodes (update timestamps when dropping real NOAA READY tdump exports)
DEFAULT_PUNE_EPISODES = [
    {"episode_id": "ep01_shivajinagar", "station": "Shivajinagar", "lat": 18.5204, "lon": 73.8567, "timestamp": "2026-12-07T18:00:00"},
    {"episode_id": "ep02_katraj", "station": "Katraj", "lat": 18.4575, "lon": 73.8677, "timestamp": "2026-12-07T18:00:00"},
    {"episode_id": "ep03_hadapsar", "station": "Hadapsar", "lat": 18.5089, "lon": 73.9260, "timestamp": "2026-12-07T18:00:00"},
    {"episode_id": "ep04_bhosari", "station": "Bhosari", "lat": 18.6298, "lon": 73.8478, "timestamp": "2026-12-07T18:00:00"},
    {"episode_id": "ep05_pimpri", "station": "Pimpri-Chinchwad", "lat": 18.6298, "lon": 73.7997, "timestamp": "2026-12-07T18:00:00"},
    {"episode_id": "ep06_lohegaon", "station": "Lohegaon", "lat": 18.5821, "lon": 73.9197, "timestamp": "2026-12-07T18:00:00"},
]


def haversine_km(
    lat1: float | np.ndarray,
    lon1: float | np.ndarray,
    lat2: float | np.ndarray,
    lon2: float | np.ndarray,
) -> float | np.ndarray:
    """
    Haversine great-circle distance in kilometers:
        d = 2r * arcsin(sqrt(sin^2(dphi/2) + cos(phi1)*cos(phi2)*sin^2(dlambda/2)))
    """
    phi1, lam1 = np.deg2rad(lat1), np.deg2rad(lon1)
    phi2, lam2 = np.deg2rad(lat2), np.deg2rad(lon2)
    dphi = phi2 - phi1
    dlam = lam2 - lam1

    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    dist = 2.0 * R_EARTH_KM * np.arcsin(np.sqrt(a))
    return float(dist) if np.ndim(dist) == 0 else dist


def parse_hysplit_tdump(tdump_path: str | Path) -> pd.DataFrame:
    """
    Parse a standard NOAA HYSPLIT ASCII `tdump` file using its documented header
    and fixed-width data layout:
      I6 I6 I6 I6 I6 I6 I6 I6 F8.1 F9.3 F9.3 F9.1 [F9.1 ...]
    """
    with open(tdump_path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f if line.strip()]

    if len(lines) < 5:
        raise ValueError(f"Invalid HYSPLIT tdump file (too short): {tdump_path}")

    idx = 0
    n_met_grids = int(lines[idx].split()[0])
    idx += 1 + n_met_grids

    n_trajectories = int(lines[idx].split()[0])
    idx += 1 + n_trajectories

    diag_tokens = lines[idx].split()
    n_diag = int(diag_tokens[0])
    diag_names = [name.lower() for name in diag_tokens[1 : 1 + n_diag]]
    idx += 1

    fixed_slices = [
        (0, 6),    # traj_num
        (6, 12),   # met_grid
        (12, 18),  # year
        (18, 24),  # month
        (24, 30),  # day
        (30, 36),  # hour
        (36, 42),  # minute
        (42, 48),  # forecast_hour
        (48, 56),  # age_hr (0.0, -1.0, -2.0 ...)
        (56, 65),  # lat
        (65, 74),  # lon
        (74, 83),  # height_m
    ]

    records: list[dict[str, Any]] = []
    for raw in lines[idx:]:
        try:
            if len(raw) >= 83:
                vals = [raw[a:b].strip() for a, b in fixed_slices]
                extra_raw = raw[83:]
                diag_vals = [
                    extra_raw[i * 9 : (i + 1) * 9].strip()
                    for i in range(n_diag)
                    if extra_raw[i * 9 : (i + 1) * 9].strip()
                ]
            else:
                parts = raw.split()
                vals = parts[:12]
                diag_vals = parts[12 : 12 + n_diag]

            yr = int(vals[2])
            yr_full = (2000 + yr if yr < 50 else 1900 + yr) if yr < 100 else yr
            age_hr = float(vals[8])
            rec: dict[str, Any] = {
                "traj_num": int(vals[0]),
                "timestamp": pd.Timestamp(
                    year=yr_full,
                    month=int(vals[3]),
                    day=int(vals[4]),
                    hour=int(vals[5]),
                    minute=int(vals[6]),
                ).isoformat(),
                "age_hr": age_hr,
                "hour_offset": int(round(age_hr)),
                "lat": float(vals[9]),
                "lon": float(vals[10]),
                "height_m": float(vals[11]),
            }
            for d_name, d_val in zip(diag_names, diag_vals):
                rec[d_name] = float(d_val)
            records.append(rec)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Failed to parse tdump record line: {raw!r}") from exc

    return pd.DataFrame(records)


def evaluate_against_hysplit(
    model_waypoints: list[dict[str, Any]],
    hysplit_df: pd.DataFrame,
    traj_num: int = 1,
) -> dict[str, Any]:
    """Compare one AeroSense trajectory against whole-hour steps of a parsed HYSPLIT tdump."""
    model_df = pd.DataFrame(model_waypoints)[["hour_offset", "lat", "lon"]].copy()

    ref_df = hysplit_df[hysplit_df["traj_num"] == traj_num].copy()
    # Keep only whole-hour rows in case HYSPLIT was exported with sub-hourly intervals
    whole_hr_mask = np.isclose(ref_df["age_hr"].to_numpy(), np.round(ref_df["age_hr"].to_numpy()), atol=1e-3)
    ref_df = ref_df.loc[whole_hr_mask, ["hour_offset", "lat", "lon"]].drop_duplicates(subset=["hour_offset"])

    merged = pd.merge(model_df, ref_df, on="hour_offset", suffixes=("_model", "_hysplit"))
    if merged.empty:
        raise ValueError("No overlapping hourly steps found between AeroSense and HYSPLIT.")

    merged = merged.sort_values("hour_offset", ascending=False).reset_index(drop=True)
    merged["error_km"] = haversine_km(
        merged["lat_model"].to_numpy(),
        merged["lon_model"].to_numpy(),
        merged["lat_hysplit"].to_numpy(),
        merged["lon_hysplit"].to_numpy(),
    )

    # Exclude t=0h (zero initial separation) for non-trivial transport MAE/RMSE
    eval_errors = merged.loc[merged["hour_offset"] != 0, "error_km"].to_numpy()
    if len(eval_errors) == 0:
        eval_errors = merged["error_km"].to_numpy()

    return {
        "mae_km": float(np.mean(np.abs(eval_errors))),
        "rmse_km": float(np.sqrt(np.mean(eval_errors ** 2))),
        "max_error_km": float(np.max(eval_errors)),
        "hourly_errors": merged[["hour_offset", "error_km"]].to_dict(orient="records"),
    }


def write_sample_tdump(
    tdump_path: str | Path,
    waypoints: list[dict[str, Any]],
    *,
    drift_deg_per_hour: float = 0.006,
) -> Path:
    """
    Generate a standards-compliant HYSPLIT ASCII tdump file (for pipeline testing
    before placing real NOAA READY tdump files in data/benchmarks/).
    """
    out = Path(tdump_path)
    os.makedirs(out.parent if str(out.parent) else ".", exist_ok=True)
    w0 = waypoints[0]
    ts0 = pd.Timestamp(w0["timestamp"])

    header = [
        f"{1:6d}{1:6d}",
        f"  ERA5   {ts0.year % 100:2d}  {ts0.month:2d}  {ts0.day:2d}  {ts0.hour:2d}   0",
        f"{1:6d} BACKWARD OMEGA",
        f"  {ts0.year % 100:2d}  {ts0.month:2d}  {ts0.day:2d}  {ts0.hour:2d} {w0['lat']:8.3f} {w0['lon']:8.3f} {w0.get('altitude_m', 500.0):8.1f}",
        f"{1:6d} PRESSURE",
    ]

    body = []
    for w in waypoints:
        ts = pd.Timestamp(w["timestamp"])
        age = float(w["hour_offset"])
        lat_ref = w["lat"] + drift_deg_per_hour * abs(age)
        lon_ref = w["lon"] - drift_deg_per_hour * 0.5 * abs(age)
        alt_m = w.get("altitude_m", 500.0)
        pres = w.get("pressure_hpa", 950.0)
        line = (
            f"{1:6d}{1:6d}{ts.year % 100:6d}{ts.month:6d}{ts.day:6d}{ts.hour:6d}{ts.minute:6d}{0:6d}"
            f"{age:8.1f}{lat_ref:9.3f}{lon_ref:9.3f}{alt_m:9.1f}{pres:9.1f}"
        )
        body.append(line)

    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(header + body) + "\n")
    return out


def run_benchmark_suite(
    nc_file: str | Path,
    tdump_dir: str | Path = "data/benchmarks",
    episodes: list[dict[str, Any]] | None = None,
    hours_back: int = 6,
    nc_timezone: str = "UTC",
    generate_demo_tdumps_if_missing: bool = False,
) -> dict[str, Any]:
    """Run AeroSense vs NOAA HYSPLIT across all configured Pune spike episodes."""
    from src.trajectory import compute_back_trajectory

    episodes = episodes or DEFAULT_PUNE_EPISODES
    tdump_folder = Path(tdump_dir)
    os.makedirs(tdump_folder, exist_ok=True)

    episode_results: list[dict[str, Any]] = []
    all_errors: list[float] = []

    for ep in episodes:
        model_wps = compute_back_trajectory(
            nc_file,
            start_lat=ep["lat"],
            start_lon=ep["lon"],
            spike_hour=ep["timestamp"],
            hours_back=hours_back,
            nc_timezone=nc_timezone,
        )
        tdump_file = tdump_folder / f"tdump_{ep['episode_id']}.txt"
        if not tdump_file.exists():
            if generate_demo_tdumps_if_missing:
                write_sample_tdump(tdump_file, model_wps)
            else:
                raise FileNotFoundError(
                    f"Missing HYSPLIT reference file: {tdump_file}. "
                    "Export it from NOAA READY HYSPLIT and place it in data/benchmarks/."
                )

        hysplit_df = parse_hysplit_tdump(tdump_file)
        metrics = evaluate_against_hysplit(model_wps, hysplit_df)
        episode_results.append({"episode_id": ep["episode_id"], "station": ep["station"], **metrics})
        all_errors.extend([row["error_km"] for row in metrics["hourly_errors"] if row["hour_offset"] != 0])

    err_arr = np.asarray(all_errors, dtype=np.float64)
    summary = {
        "episodes_evaluated": len(episode_results),
        "overall_mae_km": float(np.mean(np.abs(err_arr))) if len(err_arr) else 0.0,
        "overall_rmse_km": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) else 0.0,
        "max_error_km": float(np.max(err_arr)) if len(err_arr) else 0.0,
        "episodes": episode_results,
    }

    report_path = tdump_folder / "hysplit_benchmark_summary.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    from src.trajectory import create_synthetic_era5_3d_nc

    nc_path = create_synthetic_era5_3d_nc("data/test_era5_3d_pune.nc")
    report = run_benchmark_suite(
        nc_path,
        tdump_dir="data/benchmarks",
        hours_back=6,
        generate_demo_tdumps_if_missing=True,
    )
    print(f"[OK] HYSPLIT Benchmark Complete ({report['episodes_evaluated']} Pune episodes):")
    print(f"     Overall MAE  : {report['overall_mae_km']:.2f} km")
    print(f"     Overall RMSE : {report['overall_rmse_km']:.2f} km")
    print(f"     Max Error    : {report['max_error_km']:.2f} km")
    for ep in report["episodes"]:
        print(f"     - {ep['station']:16s} | MAE={ep['mae_km']:.2f} km | RMSE={ep['rmse_km']:.2f} km")