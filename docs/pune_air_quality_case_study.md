# Pune Air Quality Case Study — Historical Observations

## 1. Purpose

This dataset adds CPCB historical air-quality observations to selected Pune HYSPLIT trajectory benchmark episodes. It provides pollutant context but does not independently establish emission sources.

## 2. Data Sources

- Air-quality observations: CPCB All India CAQMS Data Repository.
- Meteorological context: Open-Meteo Historical Archive (ERA5-based).
- Trajectory benchmarks: HYSPLIT episode files in `data/benchmarks/`.

Original CPCB downloads are retained locally in `data/benchmarks/air_quality_raw/`.

## 3. Observation Coverage

| Episode | Station | Date | Records |
|---|---|---|---:|
| EP01 | Revenue Colony–Shivajinagar | 2025-12-10 | 24 |
| EP02 | Bhosari | 2026-04-15 | Unavailable |
| EP03 | Lohegaon | 2026-07-20 | Unavailable |
| EP04 | Hadapsar | 2026-10-25 | 24 |

Unavailable stations have not been replaced with measurements from other locations.

## 4. Daily Pollutant Summary

Concentrations are in µg/m³.

| Episode | Pollutant | Mean | Maximum | Peak timestamp |
|---|---|---:|---:|---|
| EP01 | PM2.5 | 104.46 | 181.98 | 07:00 |
| EP01 | PM10 | 237.46 | 357.04 | 07:00 |
| EP01 | NO2 | 50.28 | 74.42 | 16:00 |
| EP01 | SO2 | 9.45 | 23.76 | 11:00 |
| EP04 | PM2.5 | 69.32 | 109.28 | 00:00 |
| EP04 | PM10 | 129.82 | 189.16 | 23:00 |
| EP04 | NO2 | 56.36 | 101.11 | 07:00 |
| EP04 | SO2 | Missing | Missing | Missing |

Machine-generated results: `data/benchmarks/air_quality_episode_summary.csv`.

## 5. Data Quality and Limitations

- EP01 has 24 valid hourly readings for all four pollutants.
- EP04 has 24 valid readings for PM2.5, PM10 and NO2.
- EP04 SO2 readings are missing for all 24 hours.
- CPCB timestamp timezone and hourly timestamp convention have not yet been verified. Original timestamps are preserved.
- Hadapsar meteorological fields were missing for the selected day. Meteorological context is maintained separately.
- EP02 and EP03 have no matching station observations in this dataset.
- Daily averages describe station observations, not pollution levels across the entire city or industrial areas.
- HYSPLIT trajectory/geofence intersections indicate geometric overlap, not proof of emissions or source attribution.
- These observations alone cannot establish that a particular industrial area caused the recorded pollution.

## 6. Reproducibility

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe src/air_quality_summary.py
```

This regenerates `data/benchmarks/air_quality_episode_summary.csv` from the episode-specific CSV files.