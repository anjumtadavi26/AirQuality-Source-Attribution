from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
import numpy as np
import requests
import xarray as xr

# 3x3 spatial grid across Pune & northern MIDC industrial corridors
LATS = [18.35, 18.55, 18.75]
LONS = [73.70, 73.95, 74.20]
CACHE_DIR = Path("data/cache")


def _api_base_for_date(target_date) -> str:
    is_recent = (datetime.now(timezone.utc).date() - target_date) <= timedelta(days=5)
    return (
        "https://api.open-meteo.com/v1/forecast"
        if is_recent
        else "https://archive-api.open-meteo.com/v1/archive"
    )


def get_atmosphere_data(
    date_str: str = "2025-11-15",
    save_path: Optional[str | Path] = "data/pune_elite_grid.nc",
    end_date_str: Optional[str] = None,
    use_cache: bool = True,
    cache_dir: Path | str = CACHE_DIR,
    offline: bool = False,
):
    """
    Fetches 3x3 ERA5 wind fields (10m & 100m) + Boundary Layer Height
    and Copernicus CAMS chemical tracers (PM2.5, PM10, SO2, NO2, CO) for Pune.
    """
    end_str = end_date_str or date_str
    cache_file = Path(cache_dir) / f"pune_grid_{date_str}_to_{end_str}.nc"

    if use_cache and cache_file.exists():
        with xr.open_dataset(cache_file) as cached:
            ds = cached.load()
        if save_path is not None:
            save_p = Path(save_path)
            save_p.parent.mkdir(parents=True, exist_ok=True)
            if save_p.resolve() != cache_file.resolve():
                ds.to_netcdf(save_p)
        pblh_vals = ds["pbl_height"].values
        return {
            "nc_path": str(save_path) if save_path is not None else str(cache_file),
            "cache_path": str(cache_file),
            "dataset": ds,
            "latest_tracers": {
                "pm2_5": round(float(np.nanmean(ds["pm2_5"].values)), 2),
                "pm10": round(float(np.nanmean(ds["pm10"].values)), 2) if "pm10" in ds else 0.0,
                "so2": round(float(np.nanmean(ds["so2"].values)), 2),
                "no2": round(float(np.nanmean(ds["no2"].values)), 2),
                "co": round(float(np.nanmean(ds["co"].values)), 2) if "co" in ds else 0.0,
                "avg_pblh": round(float(np.nanmean(pblh_vals)), 1),
            },
        }

    if offline:
        raise FileNotFoundError(f"Offline mode enabled and cache file missing: {cache_file}")

    lat_pairs = [str(lat) for lat in LATS for _ in LONS]
    lon_pairs = [str(lon) for _ in LATS for lon in LONS]

    start_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    base_url = _api_base_for_date(start_dt)

    era5_url = (
        f"{base_url}?latitude={','.join(lat_pairs)}&longitude={','.join(lon_pairs)}"
        f"&start_date={date_str}&end_date={end_str}"
        "&hourly=wind_speed_10m,wind_direction_10m,wind_speed_100m,wind_direction_100m,boundary_layer_height"
        "&wind_speed_unit=ms"
    )
    grid_res = requests.get(era5_url, timeout=30).json()
    if isinstance(grid_res, dict):
        grid_res = [grid_res]

    times = grid_res[0]["hourly"]["time"]
    n_t = len(times)

    u10, v10 = np.zeros((n_t, 3, 3)), np.zeros((n_t, 3, 3))
    u100, v100 = np.zeros((n_t, 3, 3)), np.zeros((n_t, 3, 3))
    pblh = np.zeros((n_t, 3, 3))

    for idx, cell in enumerate(grid_res[:9]):
        i, j = divmod(idx, 3)
        h = cell["hourly"]
        s10, d10 = np.array(h["wind_speed_10m"], float), np.radians(h["wind_direction_10m"])
        s100, d100 = np.array(h["wind_speed_100m"], float), np.radians(h["wind_direction_100m"])

        # Convert meteorological wind direction (coming FROM) to Cartesian u/v vectors
        u10[:, i, j], v10[:, i, j] = -s10 * np.sin(d10), -s10 * np.cos(d10)
        u100[:, i, j], v100[:, i, j] = -s100 * np.sin(d100), -s100 * np.cos(d100)
        pblh[:, i, j] = np.array(h["boundary_layer_height"], float)

    # Fetch Copernicus CAMS chemical tracers for central Pune
    cams_url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude=18.5204&longitude=73.8567&start_date={date_str}&end_date={end_str}"
        "&hourly=pm2_5,pm10,sulphur_dioxide,nitrogen_dioxide,carbon_monoxide"
    )
    cams_hourly = requests.get(cams_url, timeout=30).json()["hourly"]

    ds = xr.Dataset(
        {
            "u10": (["time", "lat", "lon"], u10, {"units": "m/s", "long_name": "10m Surface U-Wind"}),
            "v10": (["time", "lat", "lon"], v10, {"units": "m/s", "long_name": "10m Surface V-Wind"}),
            "u100": (["time", "lat", "lon"], u100, {"units": "m/s", "long_name": "100m Smokestack U-Wind"}),
            "v100": (["time", "lat", "lon"], v100, {"units": "m/s", "long_name": "100m Smokestack V-Wind"}),
            "pbl_height": (["time", "lat", "lon"], pblh, {"units": "m", "long_name": "Boundary Layer Height"}),
            "pm2_5": (["time"], np.array(cams_hourly["pm2_5"], float), {"units": "ug/m3"}),
            "pm10": (["time"], np.array(cams_hourly["pm10"], float), {"units": "ug/m3"}),
            "so2": (["time"], np.array(cams_hourly["sulphur_dioxide"], float), {"units": "ug/m3"}),
            "no2": (["time"], np.array(cams_hourly["nitrogen_dioxide"], float), {"units": "ug/m3"}),
            "co": (["time"], np.array(cams_hourly["carbon_monoxide"], float), {"units": "ug/m3"}),
        },
        coords={"time": times, "lat": LATS, "lon": LONS},
        attrs={
            "title": "Pune Industrial Corridor 3D Atmospheric & Chemical Grid",
            "start_date": date_str,
            "end_date": end_str,
        },
    )

    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(cache_file)

    if save_path is not None:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(save_p)

    return {
        "nc_path": str(save_path) if save_path is not None else str(cache_file),
        "cache_path": str(cache_file),
        "dataset": ds,
        "latest_tracers": {
            "pm2_5": round(float(np.nanmean(ds["pm2_5"].values)), 2),
            "pm10": round(float(np.nanmean(ds["pm10"].values)), 2),
            "so2": round(float(np.nanmean(ds["so2"].values)), 2),
            "no2": round(float(np.nanmean(ds["no2"].values)), 2),
            "co": round(float(np.nanmean(ds["co"].values)), 2),
            "avg_pblh": round(float(np.nanmean(pblh)), 1),
        },
    }


def get_atmosphere_for_spike(
    spike_time: datetime,
    lookback_hours: int = 48,
    save_path: Optional[str | Path] = "data/pune_elite_grid.nc",
    use_cache: bool = True,
    cache_dir: Path | str = CACHE_DIR,
    offline: bool = False,
):
    """Dynamic lookback wrapper triggered by a spike timestamp T0 -> [T0 - lookback_hours, T0]."""
    end_utc = spike_time.astimezone(timezone.utc) if spike_time.tzinfo else spike_time.replace(tzinfo=timezone.utc)
    start_utc = end_utc - timedelta(hours=lookback_hours)
    return get_atmosphere_data(
        date_str=start_utc.strftime("%Y-%m-%d"),
        end_date_str=end_utc.strftime("%Y-%m-%d"),
        save_path=save_path,
        use_cache=use_cache,
        cache_dir=cache_dir,
        offline=offline,
    )


if __name__ == "__main__":
    result = get_atmosphere_data("2025-11-15")
    print("Saved NetCDF:", result["nc_path"])
    print("Dimensions:", dict(result["dataset"].sizes))
    print("Daily Mean Tracers:", result["latest_tracers"])
