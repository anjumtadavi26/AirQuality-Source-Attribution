"""
AeroSense Phase 2/3 — NOAA HYSPLIT Scientific Benchmark (benchmarks/hysplit_eval.py)

Evaluates AeroSense's Petterssen backward trajectories and 9-member uncertainty
ensembles against reference NOAA HYSPLIT ASCII `tdump` files across 4 seasonal Pune episodes:
  - Auto-fetches and caches regional Open-Meteo ERA5 100 m wind grids (UTC/GMT)
  - Mean & median horizontal Haversine separation error (km) at t = -6h, -12h, -24h
  - Overall & per-episode centerline MAE and RMSE (km)
  - Shapely containment check: whether the HYSPLIT path falls inside the 9-member ensemble spread
  - Report-ready comparison figures (PNG) and summary tables (CSV, Markdown, JSON)
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import timezone
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import xarray as xr
from shapely.geometry import Point, shape

# Allow running directly via `python benchmarks/hysplit_eval.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

R_EARTH_KM = 6371.0
HORIZON_HOURS = (-6, -12, -24)
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# 4 seasonal Pune benchmark episodes matching the real NOAA READY GFS 0.25° tdump files
DEFAULT_PUNE_EPISODES = [
    {
        "episode_id": "ep01_shivajinagar",
        "station": "Shivajinagar",
        "regime": "Winter ENE",
        "lat": 18.5204,
        "lon": 73.8567,
        "timestamp": "2025-12-10T18:00:00+00:00",
        "start_pressure_hpa": 931.0,
    },
    {
        "episode_id": "ep02_bhosari",
        "station": "Bhosari MIDC",
        "regime": "Pre-Monsoon WNW",
        "lat": 18.6298,
        "lon": 73.8478,
        "timestamp": "2026-04-15T12:00:00+00:00",
        "start_pressure_hpa": 923.3,
    },
    {
        "episode_id": "ep03_lohegaon",
        "station": "Lohegaon",
        "regime": "Monsoon SW",
        "lat": 18.5821,
        "lon": 73.9197,
        "timestamp": "2026-07-20T12:00:00+00:00",
        "start_pressure_hpa": 924.5,
    },
    {
        "episode_id": "ep04_hadapsar",
        "station": "Hadapsar",
        "regime": "Post-Monsoon Loop",
        "lat": 18.5089,
        "lon": 73.9260,
        "timestamp": "2026-10-25T18:00:00+00:00",
        "start_pressure_hpa": 930.2,
    },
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
        (48, 56),  # age_hr (0.0, -1.0, -2.0 ... -24.0)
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


def fetch_regional_era5_grid(
    hysplit_df: pd.DataFrame,
    episode_id: str,
    timestamp: str,
    hours_back: int = 24,
    *,
    grid_dir: str | Path = "data/benchmarks/grids",
    grid_n: int = 5,
    pad_deg: float = 1.0,
    force_refresh: bool = False,
) -> tuple[Path, bool]:
    """
    Fetch and cache a regional (grid_n x grid_n) hourly 100 m ERA5 wind grid from
    Open-Meteo's Historical Archive API spanning the episode's full 24h bounding box.

    Returns (nc_path, downloaded_from_network).
    """
    out_dir = Path(grid_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / f"era5_{episode_id}.nc"

    if cache_file.exists() and not force_refresh:
        return cache_file, False

    lat_min = max(-89.5, round(float(hysplit_df["lat"].min()) - pad_deg, 2))
    lat_max = min(89.5, round(float(hysplit_df["lat"].max()) + pad_deg, 2))
    lon_min = max(-179.5, round(float(hysplit_df["lon"].min()) - pad_deg, 2))
    lon_max = min(179.5, round(float(hysplit_df["lon"].max()) + pad_deg, 2))

    lats = np.round(np.linspace(lat_min, lat_max, grid_n), 4)
    lons = np.round(np.linspace(lon_min, lon_max, grid_n), 4)

    lat_list = [f"{la:.4f}" for la in lats for _ in lons]
    lon_list = [f"{lo:.4f}" for _ in lats for lo in lons]

    end_utc = pd.Timestamp(timestamp)
    if end_utc.tzinfo is not None:
        end_utc = end_utc.tz_convert("UTC")
    start_utc = end_utc - pd.Timedelta(hours=hours_back)

    params = {
        "latitude": ",".join(lat_list),
        "longitude": ",".join(lon_list),
        "start_date": start_utc.strftime("%Y-%m-%d"),
        "end_date": end_utc.strftime("%Y-%m-%d"),
        "hourly": "wind_speed_100m,wind_direction_100m",
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }

    print(
        f"[FETCH] {episode_id}: {grid_n}x{grid_n} ERA5 100m grid "
        f"[{lat_min:.2f}–{lat_max:.2f}°N, {lon_min:.2f}–{lon_max:.2f}°E] "
        f"({params['start_date']} to {params['end_date']} UTC)..."
    )
    resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()

    if isinstance(payload, dict):
        if payload.get("error"):
            raise RuntimeError(f"Open-Meteo API error for {episode_id}: {payload.get('reason')}")
        payload = [payload]

    expected = grid_n * grid_n
    if len(payload) != expected:
        raise RuntimeError(f"Expected {expected} grid cells from Open-Meteo, got {len(payload)}.")

    times = pd.to_datetime(payload[0]["hourly"]["time"]).to_numpy(dtype="datetime64[ns]")
    n_t = len(times)
    u100 = np.zeros((n_t, grid_n, grid_n), dtype=np.float64)
    v100 = np.zeros((n_t, grid_n, grid_n), dtype=np.float64)

    for idx, cell in enumerate(payload):
        i, j = divmod(idx, grid_n)
        h = cell["hourly"]
        spd = pd.Series(h["wind_speed_100m"], dtype=float).interpolate().bfill().ffill().to_numpy()
        wdir_rad = np.deg2rad(
            pd.Series(h["wind_direction_100m"], dtype=float).interpolate().bfill().ffill().to_numpy()
        )
        # Convert meteorological wind direction (coming FROM) into Cartesian (u, v) vectors
        u100[:, i, j] = -spd * np.sin(wdir_rad)
        v100[:, i, j] = -spd * np.cos(wdir_rad)

    ds = xr.Dataset(
        data_vars={
            "u100": (("time", "lat", "lon"), u100, {"units": "m s-1", "long_name": "ERA5 100m U-wind"}),
            "v100": (("time", "lat", "lon"), v100, {"units": "m s-1", "long_name": "ERA5 100m V-wind"}),
        },
        coords={"time": times, "lat": lats, "lon": lons},
        attrs={
            "source": "Open-Meteo Historical Archive (ERA5 100m)",
            "episode_id": episode_id,
            "timezone": "UTC",
        },
    )
    ds.to_netcdf(cache_file)
    return cache_file, True


def _check_ensemble_containment(
    merged_df: pd.DataFrame,
    ensemble_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Check whether HYSPLIT waypoints fall inside the 9-member corridor and hourly hulls."""
    if ensemble_result is None:
        return {
            "corridor_containment_pct": None,
            "hourly_hull_containment_pct": None,
            "corridor_hits": None,
            "hourly_hull_hits": None,
            "evaluated_hours": 0,
            "within_ensemble_spread": None,
        }

    corridor_poly = shape(ensemble_result["corridor_envelope"])
    hourly_polys = {
        int(h["hour_offset"]): shape(h["geometry"])
        for h in ensemble_result.get("hourly_hulls", [])
    }

    eval_rows = merged_df[merged_df["hour_offset"] != 0]
    if eval_rows.empty:
        eval_rows = merged_df

    corridor_hits = 0
    hourly_hits = 0
    total = len(eval_rows)

    for _, row in eval_rows.iterrows():
        pt = Point(float(row["lon_hysplit"]), float(row["lat_hysplit"]))
        h_off = int(row["hour_offset"])
        if corridor_poly.covers(pt):
            corridor_hits += 1
        if h_off in hourly_polys and hourly_polys[h_off].covers(pt):
            hourly_hits += 1

    corridor_pct = round(100.0 * corridor_hits / total, 1) if total else 0.0
    hourly_pct = round(100.0 * hourly_hits / total, 1) if total else 0.0

    return {
        "corridor_containment_pct": corridor_pct,
        "hourly_hull_containment_pct": hourly_pct,
        "corridor_hits": corridor_hits,
        "hourly_hull_hits": hourly_hits,
        "evaluated_hours": total,
        "within_ensemble_spread": bool(corridor_hits == total) if total else False,
    }


def evaluate_against_hysplit(
    model_waypoints: list[dict[str, Any]],
    hysplit_df: pd.DataFrame,
    traj_num: int = 1,
    ensemble_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Compare one AeroSense trajectory (and optional 9-member ensemble) against whole-hour
    steps of a parsed HYSPLIT tdump DataFrame.
    """
    model_df = pd.DataFrame(model_waypoints)[["hour_offset", "lat", "lon"]].copy()

    ref_df = hysplit_df[hysplit_df["traj_num"] == traj_num].copy()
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

    eval_errors = merged.loc[merged["hour_offset"] != 0, "error_km"].to_numpy()
    if len(eval_errors) == 0:
        eval_errors = merged["error_km"].to_numpy()

    err_by_hour = {
        int(row["hour_offset"]): float(row["error_km"])
        for _, row in merged.iterrows()
    }
    horizon_errors = {
        f"t_{abs(h)}h_km": round(err_by_hour[h], 2) if h in err_by_hour else None
        for h in HORIZON_HOURS
    }
    containment = _check_ensemble_containment(merged, ensemble_result)

    return {
        "mae_km": float(np.mean(np.abs(eval_errors))),
        "median_km": float(np.median(eval_errors)),
        "rmse_km": float(np.sqrt(np.mean(eval_errors ** 2))),
        "max_error_km": float(np.max(eval_errors)),
        "horizon_errors_km": horizon_errors,
        "ensemble_containment": containment,
        "hourly_errors": merged[["hour_offset", "error_km"]].to_dict(orient="records"),
    }


def write_sample_tdump(
    tdump_path: str | Path,
    waypoints: list[dict[str, Any]],
    *,
    drift_deg_per_hour: float = 0.004,
) -> Path:
    """
    Generate a standards-compliant HYSPLIT ASCII tdump file (used by tests/test_smoke.py).
    """
    out = Path(tdump_path)
    os.makedirs(out.parent if str(out.parent) else ".", exist_ok=True)
    w0 = waypoints[0]
    ts0 = pd.Timestamp(w0["timestamp"])

    header = [
        f"{1:6d}{1:6d}",
        f"  GFSQ   {ts0.year % 100:2d}  {ts0.month:2d}  {ts0.day:2d}  {ts0.hour:2d}   0",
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


def _draw_comparison_axes(
    ax: plt.Axes,
    station: str,
    regime: str,
    ensemble_result: dict[str, Any],
    hysplit_df: pd.DataFrame,
    metrics: dict[str, Any],
    *,
    show_legend: bool = True,
    show_metrics_box: bool = True,
) -> None:
    """Draw AeroSense centerline, 9-member ensemble spread, and NOAA HYSPLIT path with clean layout."""
    env = ensemble_result["corridor_envelope"]
    if env["type"] == "Polygon":
        poly_xy = env["coordinates"][0]
        ax.add_patch(
            patches.Polygon(
                poly_xy,
                closed=True,
                facecolor="#93c5fd",
                edgecolor="#3b82f6",
                alpha=0.22,
                linestyle="--",
                label="9-Member Ensemble Corridor",
                zorder=1,
            )
        )

    for idx, m in enumerate(ensemble_result["members"][1:]):
        m_lons = [w["lon"] for w in m["waypoints"]]
        m_lats = [w["lat"] for w in m["waypoints"]]
        ax.plot(
            m_lons,
            m_lats,
            color="#60a5fa",
            linewidth=0.9,
            alpha=0.55,
            label="Ensemble Members (n=8)" if idx == 0 else None,
            zorder=2,
        )

    central = ensemble_result["central_trajectory"]
    m_lons = [w["lon"] for w in central]
    m_lats = [w["lat"] for w in central]
    ax.plot(m_lons, m_lats, color="#1d4ed8", linewidth=2.4, label="AeroSense Petterssen (ERA5)", zorder=4)

    ref = hysplit_df[hysplit_df["traj_num"] == 1].sort_values("age_hr", ascending=False)
    h_lons = ref["lon"].to_numpy()
    h_lats = ref["lat"].to_numpy()
    ax.plot(
        h_lons,
        h_lats,
        color="#dc2626",
        linewidth=2.2,
        linestyle="--",
        label="NOAA HYSPLIT (GFS 0.25°)",
        zorder=5,
    )

    ax.scatter(
        m_lons[0],
        m_lats[0],
        s=150,
        marker="*",
        color="#111827",
        edgecolor="white",
        zorder=6,
        label="Receptor (t=0h)",
    )
    for h_mark in HORIZON_HOURS:
        m_pt = next((w for w in central if w["hour_offset"] == h_mark), None)
        h_row = ref[ref["hour_offset"] == h_mark]
        if m_pt is not None:
            ax.scatter(m_pt["lon"], m_pt["lat"], s=38, color="#1d4ed8", edgecolor="white", zorder=6)
            ax.annotate(
                f"{h_mark}h",
                xy=(m_pt["lon"], m_pt["lat"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7.6,
                color="#1e3a8a",
                fontweight="bold",
                zorder=7,
            )
        if not h_row.empty:
            ax.scatter(
                float(h_row.iloc[0]["lon"]),
                float(h_row.iloc[0]["lat"]),
                s=38,
                marker="s",
                color="#dc2626",
                edgecolor="white",
                zorder=6,
            )

    mean_lat = float(np.mean(np.concatenate([m_lats, h_lats])))
    ax.set_aspect(1.0 / np.cos(np.deg2rad(mean_lat)))
    ax.margins(0.14)
    ax.set_xlabel("Longitude (°E)", fontsize=8.8)
    ax.set_ylabel("Latitude (°N)", fontsize=8.8)
    ax.grid(True, linestyle="--", alpha=0.4)

    if show_metrics_box:
        hz = metrics["horizon_errors_km"]
        cont = metrics["ensemble_containment"]
        subtitle = (
            f"RMSE: {metrics['rmse_km']:.1f} km | MAE: {metrics['mae_km']:.1f} km | "
            f"In Corridor: {cont['corridor_containment_pct']}%\n"
            f"Err -6h / -12h / -24h: {hz['t_6h_km']} / {hz['t_12h_km']} / {hz['t_24h_km']} km"
        )
        ax.set_title(f"{station} ({regime})\n{subtitle}", fontsize=8.8, fontweight="bold", pad=8)
    else:
        ax.set_title(f"{station} ({regime})", fontsize=10, fontweight="bold")

    if show_legend:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=2,
            fontsize=8.2,
            framealpha=0.95,
        )


def export_comparison_figures(
    episode_bundles: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    synthetic_notice: bool = False,
) -> dict[str, str]:
    """Export both a clean single-episode hero chart and a multi-episode comparison grid."""
    out_folder = Path(output_dir)
    out_folder.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    if not episode_bundles:
        return saved

    suffix = "\n[SYNTHETIC DEMO — REPLACE WITH REAL NOAA TDUMP]" if synthetic_notice else ""

    # 1. Single-episode hero figure for slides
    first = episode_bundles[0]
    fig, ax = plt.subplots(figsize=(8.6, 7.6), dpi=180)
    _draw_comparison_axes(
        ax,
        first["station"],
        first["regime"],
        first["ensemble"],
        first["hysplit_df"],
        first["metrics"],
        show_legend=True,
        show_metrics_box=True,
    )
    fig.suptitle(f"AeroSense vs. NOAA HYSPLIT 24h Back-Trajectory Comparison{suffix}", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    hero_path = out_folder / "hysplit_comparison_hero.png"
    fig.savefig(hero_path, dpi=180)
    plt.close(fig)
    saved["hero_figure"] = str(hero_path)

    # 2. Multi-episode grid (clean 2x2 for 4 episodes) with one shared bottom legend
    n = len(episode_bundles)
    ncols = 2 if n == 4 else min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 5.4 * nrows), dpi=160, squeeze=False)
    for idx, bundle in enumerate(episode_bundles):
        r, c = divmod(idx, ncols)
        _draw_comparison_axes(
            axes[r][c],
            bundle["station"],
            bundle["regime"],
            bundle["ensemble"],
            bundle["hysplit_df"],
            bundle["metrics"],
            show_legend=False,
            show_metrics_box=True,
        )
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.0, framealpha=0.95)
    fig.suptitle(f"AeroSense vs. NOAA HYSPLIT — Multi-Season Pune Benchmark{suffix}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.07, 1, 0.94])
    grid_path = out_folder / "hysplit_comparison_grid.png"
    fig.savefig(grid_path, dpi=160)
    plt.close(fig)
    saved["grid_figure"] = str(grid_path)

    return saved


def export_summary_tables(
    summary: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    """Export per-episode & aggregate benchmark metrics as CSV and report-ready Markdown."""
    out_folder = Path(output_dir)
    out_folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for ep in summary["episodes"]:
        hz = ep["horizon_errors_km"]
        cont = ep["ensemble_containment"]
        rows.append(
            {
                "Episode": ep["episode_id"],
                "Station": ep["station"],
                "Regime": ep.get("regime", ""),
                "Timestamp_UTC": ep.get("timestamp", ""),
                "Err_-6h_km": hz["t_6h_km"],
                "Err_-12h_km": hz["t_12h_km"],
                "Err_-24h_km": hz["t_24h_km"],
                "MAE_km": round(ep["mae_km"], 2),
                "Median_km": round(ep["median_km"], 2),
                "RMSE_km": round(ep["rmse_km"], 2),
                "In_Corridor_pct": cont["corridor_containment_pct"],
                "In_Hourly_Hull_pct": cont["hourly_hull_containment_pct"],
            }
        )

    df = pd.DataFrame(rows)
    csv_path = out_folder / "hysplit_summary_table.csv"
    df.to_csv(csv_path, index=False)

    headers = [
        "Station",
        "Regime",
        "Date (UTC)",
        "-6h Err (km)",
        "-12h Err (km)",
        "-24h Err (km)",
        "Centerline RMSE (km)",
        "In 9-Mem Corridor (%)",
        "In Hourly Hull (%)",
    ]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        date_short = str(r["Timestamp_UTC"])[:16].replace("T", " ")
        md_lines.append(
            f"| {r['Station']} | {r['Regime']} | {date_short} | {r['Err_-6h_km']} | "
            f"{r['Err_-12h_km']} | {r['Err_-24h_km']} | {r['RMSE_km']:.2f} | "
            f"{r['In_Corridor_pct']}% | {r['In_Hourly_Hull_pct']}% |"
        )

    agg = summary["horizon_summary_km"]
    md_lines.extend(
        [
            "",
            "### Aggregate Statistics Across Episodes",
            "",
            "| Horizon / Metric | Mean (km) | Median (km) |",
            "| --- | --- | --- |",
            f"| t = -6h | {agg['t_6h']['mean_km']} | {agg['t_6h']['median_km']} |",
            f"| t = -12h | {agg['t_12h']['mean_km']} | {agg['t_12h']['median_km']} |",
            f"| t = -24h | {agg['t_24h']['mean_km']} | {agg['t_24h']['median_km']} |",
            f"| Overall Centerline MAE | {summary['overall_mae_km']:.2f} | {summary['overall_median_km']:.2f} |",
            f"| Overall Centerline RMSE | {summary['overall_rmse_km']:.2f} | — |",
            f"| Mean 9-Member Corridor Containment | {summary['mean_corridor_containment_pct']:.1f}% | — |",
        ]
    )

    md_path = out_folder / "hysplit_summary_table.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return {"csv_table": str(csv_path), "markdown_table": str(md_path)}


def run_benchmark_suite(
    nc_file: str | Path | None = None,
    tdump_dir: str | Path = "data/benchmarks",
    episodes: list[dict[str, Any]] | None = None,
    hours_back: int = 24,
    nc_timezone: str = "UTC",
    fetch_regional_era5: bool = True,
    generate_demo_tdumps_if_missing: bool = False,
    export_outputs: bool = True,
) -> dict[str, Any]:
    """
    Run AeroSense + 9-member ensemble vs NOAA HYSPLIT across Pune episodes.
    When `nc_file` is None and `fetch_regional_era5=True`, automatically downloads and caches
    a regional 5x5 Open-Meteo ERA5 100 m wind grid covering each episode's full 24h path.
    """
    from src.trajectory import _load_atmosphere_grid, compute_trajectory_ensemble

    episodes = episodes or DEFAULT_PUNE_EPISODES
    tdump_folder = Path(tdump_dir)
    os.makedirs(tdump_folder, exist_ok=True)

    episode_results: list[dict[str, Any]] = []
    episode_bundles: list[dict[str, Any]] = []
    all_errors: list[float] = []
    horizon_buckets: dict[str, list[float]] = {f"t_{abs(h)}h": [] for h in HORIZON_HOURS}
    corridor_pcts: list[float] = []
    used_synthetic = False

    for ep in episodes:
        tdump_file = tdump_folder / f"tdump_{ep['episode_id']}.txt"
        hysplit_df = parse_hysplit_tdump(tdump_file) if tdump_file.exists() else None

        grid_src = ep.get("nc_file", nc_file)
        if grid_src is None:
            if fetch_regional_era5 and hysplit_df is not None:
                grid_src, downloaded = fetch_regional_era5_grid(
                    hysplit_df,
                    ep["episode_id"],
                    ep["timestamp"],
                    hours_back=hours_back,
                    grid_dir=tdump_folder / "grids",
                )
                if downloaded:
                    time.sleep(0.8)  # Polite pacing between Open-Meteo API calls
            else:
                peak_dt = pd.Timestamp(ep["timestamp"]).to_pydatetime()
                if peak_dt.tzinfo is None:
                    peak_dt = peak_dt.replace(tzinfo=timezone.utc)
                grid_src = _load_atmosphere_grid(peak_dt, hours_back, nc_timezone=nc_timezone)

        ens = compute_trajectory_ensemble(
            grid_src,
            ep,
            hours_back=hours_back,
            nc_timezone=nc_timezone,
        )
        model_wps = ens["central_trajectory"]

        if hysplit_df is None:
            if generate_demo_tdumps_if_missing:
                write_sample_tdump(tdump_file, model_wps)
                hysplit_df = parse_hysplit_tdump(tdump_file)
                used_synthetic = True
            else:
                raise FileNotFoundError(
                    f"Missing HYSPLIT reference file: {tdump_file}. "
                    "Export it from NOAA READY HYSPLIT and place it in data/benchmarks/."
                )

        metrics = evaluate_against_hysplit(model_wps, hysplit_df, ensemble_result=ens)

        episode_results.append(
            {
                "episode_id": ep["episode_id"],
                "station": ep["station"],
                "regime": ep.get("regime", ""),
                "timestamp": ep["timestamp"],
                **metrics,
            }
        )
        episode_bundles.append(
            {
                "station": ep["station"],
                "regime": ep.get("regime", ""),
                "ensemble": ens,
                "hysplit_df": hysplit_df,
                "metrics": metrics,
            }
        )

        all_errors.extend([row["error_km"] for row in metrics["hourly_errors"] if row["hour_offset"] != 0])
        for h in HORIZON_HOURS:
            val = metrics["horizon_errors_km"][f"t_{abs(h)}h_km"]
            if val is not None:
                horizon_buckets[f"t_{abs(h)}h"].append(val)
        c_pct = metrics["ensemble_containment"]["corridor_containment_pct"]
        if c_pct is not None:
            corridor_pcts.append(c_pct)

    err_arr = np.asarray(all_errors, dtype=np.float64)
    horizon_summary: dict[str, dict[str, float | None]] = {}
    for key, vals in horizon_buckets.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            horizon_summary[key] = {
                "mean_km": round(float(np.mean(arr)), 2),
                "median_km": round(float(np.median(arr)), 2),
            }
        else:
            horizon_summary[key] = {"mean_km": None, "median_km": None}

    summary: dict[str, Any] = {
        "synthetic_demo_used": used_synthetic,
        "lookback_hours": hours_back,
        "episodes_evaluated": len(episode_results),
        "overall_mae_km": float(np.mean(np.abs(err_arr))) if len(err_arr) else 0.0,
        "overall_median_km": float(np.median(err_arr)) if len(err_arr) else 0.0,
        "overall_rmse_km": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) else 0.0,
        "max_error_km": float(np.max(err_arr)) if len(err_arr) else 0.0,
        "horizon_summary_km": horizon_summary,
        "mean_corridor_containment_pct": round(float(np.mean(corridor_pcts)), 1) if corridor_pcts else 0.0,
        "episodes": episode_results,
    }

    if export_outputs:
        tables = export_summary_tables(summary, tdump_folder)
        figures = export_comparison_figures(episode_bundles, tdump_folder, synthetic_notice=used_synthetic)
        summary["artifacts"] = {**tables, **figures}

    report_path = tdump_folder / "hysplit_benchmark_summary.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    report = run_benchmark_suite(
        nc_file=None,
        tdump_dir="data/benchmarks",
        hours_back=24,
        nc_timezone="UTC",
        fetch_regional_era5=True,
        generate_demo_tdumps_if_missing=False,
        export_outputs=True,
    )
    hz = report["horizon_summary_km"]
    print(f"\n[OK] Real NOAA HYSPLIT 24h Benchmark Complete ({report['episodes_evaluated']} Pune episodes):")
    print(f"     t=-6h  Mean / Median : {hz['t_6h']['mean_km']} / {hz['t_6h']['median_km']} km")
    print(f"     t=-12h Mean / Median : {hz['t_12h']['mean_km']} / {hz['t_12h']['median_km']} km")
    print(f"     t=-24h Mean / Median : {hz['t_24h']['mean_km']} / {hz['t_24h']['median_km']} km")
    print(f"     Centerline RMSE / MAE: {report['overall_rmse_km']:.2f} / {report['overall_mae_km']:.2f} km")
    print(f"     In 9-Mem Corridor    : {report['mean_corridor_containment_pct']:.1f}%")
    print(f"     Artifacts saved      : {report['artifacts']}")