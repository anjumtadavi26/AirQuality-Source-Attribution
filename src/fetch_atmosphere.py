from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import requests
import xarray as xr

# 3x3 spatial grid across Pune & northern MIDC industrial corridors
LATS = [18.35, 18.55, 18.75]
LONS = [73.70, 73.95, 74.20]


def get_atmosphere_data(date_str: str = "2025-11-15", save_path: str = "data/pune_elite_grid.nc"):
    """
    Fetches 3x3 ERA5 wind fields (10m & 100m) + Boundary Layer Height
    and Copernicus CAMS chemical tracers (PM2.5, SO2, NO2) for Pune.
    """
    lat_pairs = [str(lat) for lat in LATS for _ in LONS]
    lon_pairs = [str(lon) for _ in LATS for lon in LONS]

    # Route automatically between Archive API (older than 5 days) and Forecast API (recent)
    target_dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    is_recent = (datetime.now(timezone.utc).date() - target_dt) <= timedelta(days=5)

    base_url = (
        "https://api.open-meteo.com/v1/forecast"
        if is_recent
        else "https://archive-api.open-meteo.com/v1/archive"
    )

    era5_url = (
        f"{base_url}?latitude={','.join(lat_pairs)}&longitude={','.join(lon_pairs)}"
        f"&start_date={date_str}&end_date={date_str}"
        "&hourly=wind_speed_10m,wind_direction_10m,wind_speed_100m,wind_direction_100m,boundary_layer_height"
        "&wind_speed_unit=ms"
    )
    grid_res = requests.get(era5_url, timeout=30).json()
    times = grid_res[0]["hourly"]["time"]
    n_t = len(times)

    u10, v10 = np.zeros((n_t, 3, 3)), np.zeros((n_t, 3, 3))
    u100, v100 = np.zeros((n_t, 3, 3)), np.zeros((n_t, 3, 3))
    pblh = np.zeros((n_t, 3, 3))

    for idx, cell in enumerate(grid_res):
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
        f"?latitude=18.5204&longitude=73.8567&start_date={date_str}&end_date={date_str}"
        "&hourly=pm2_5,sulphur_dioxide,nitrogen_dioxide"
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
            "so2": (["time"], np.array(cams_hourly["sulphur_dioxide"], float), {"units": "ug/m3"}),
            "no2": (["time"], np.array(cams_hourly["nitrogen_dioxide"], float), {"units": "ug/m3"}),
        },
        coords={"time": times, "lat": LATS, "lon": LONS},
        attrs={"title": "Pune Industrial Corridor 3D Atmospheric & Chemical Grid", "date": date_str},
    )

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(save_path)

    return {
        "nc_path": save_path,
        "dataset": ds,
        "latest_tracers": {
            "pm2_5": round(float(np.nanmean(ds["pm2_5"].values)), 2),
            "so2": round(float(np.nanmean(ds["so2"].values)), 2),
            "no2": round(float(np.nanmean(ds["no2"].values)), 2),
            "avg_pblh": round(float(np.nanmean(pblh)), 1),
        },
    }


if __name__ == "__main__":
    result = get_atmosphere_data("2025-11-15")
    print("Saved NetCDF:", result["nc_path"])
    print("Dimensions:", dict(result["dataset"].sizes))
    print("Daily Mean Tracers:", result["latest_tracers"])