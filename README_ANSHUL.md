# Anshul's modules - integration notes

Files: `src/openaq_fetch.py`, `src/geofence.py`, `src/batch_runner.py`,
`data/fixtures/openaq_pune_sample.json`, `tests/test_anshul_modules.py`.

Dependencies: `pandas geopandas shapely pyproj pyarrow requests pytest`.
Set `OPENAQ_API_KEY` in the environment (never commit it).

## Contracts assumed from teammates
- **Anjum (`src/schemas.py`)**: `SpikeEvent(station_id, station_name, pollutant, peak_time, baseline_value, spike_value, lat, lon)`,
  `TrajectoryResult(times, points[(lat, lon, hPa)], ensemble_paths[[(lat, lon)]], ensemble_bounds)`,
  `AttributionScore(...)`. A stub `schemas.py` is included - replace it with the frozen one.
- **Ameya (`src/trajectory.py`)**: `run_trajectory(spike, lookback_hours) -> TrajectoryResult`
  (times[0] = receptor time, then going backwards; ensemble members as (lat, lon) paths).
- **Ankita (`pune_midc.geojson`)**: each feature has a `name` property. A rough placeholder is in
  `data/geofences/pune_midc.geojson` for dev only.
- **Anant**: pass `fingerprint_fn(spike, traj) -> 0..1` to `run_batch` to blend chemistry (30%) into the score.

## Run
    pytest tests/test_anshul_modules.py -q
    python -m src.batch_runner --start 2026-12-02 --end 2026-12-04 --offline --demo
