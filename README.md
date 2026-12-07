# Air Quality Source Attribution Pipeline

**B.Tech CS-AI Capstone Project (Topic Review)**
Tracing urban pollution spikes backward to industrial emission corridors across Pune.

## Team
| Roll | Name | Role |
|------|------|------|
| 135 | Ameya Ahuja | Trajectory Math (Lagrangian backward wind vector solver) |
| 136 | Anant Chaturvedi (Group Leader) | Atmospheric Grid (3x3 ERA5 wind + CAMS tracer pipeline) |
| 137 | Anjum Tadavi | Repository & Docs (GitHub architecture, technical presentation) |
| 138 | Ankita Shinde | Prototype UI (interactive Streamlit dashboard) |
| 139 | Anshul Jaiswal | Ground Sensors (OpenAQ Pune spike ingestion) |

## Problem
Existing air quality monitors only show local AQI. They offer no directionality (where did the pollution come from?) and cannot tell industrial smoke from road dust.

## Our Solution
An inverse atmospheric modeling pipeline that traces city pollution spikes back to upwind industrial zones.

1. **Urban Sensor Trigger**: OpenAQ detects a local PM2.5 spike.
2. **3D Trajectory Rewind**: ERA5 winds (10m + 100m) trace the air parcel backward.
3. **Industrial Attribution**: CAMS SO2 tracers confirm industrial origin; paths are mapped to MIDC clusters.

**Expected output:** an interactive map showing the back-trajectory of each spike and a ranked list of likely MIDC source clusters.

### What we improve
- 100m wind modeling (tracks smokestack-altitude plumes)
- Inversion trapping (accounts for boundary layer lids)
- Chemical fingerprints (satellite SO2 tracers)

## Pipeline
```
ingest  ->  rewind  ->  attribute  ->  visualize
(OpenAQ)   (ERA5)      (CAMS + MIDC)   (Streamlit/Flask)
```

## Tech Stack
Python, xarray, netCDF4, SciPy, Matplotlib, Streamlit, Flask, GitHub.
Data: ECMWF ERA5, Copernicus CAMS, OpenAQ, MPCB and MIDC datasets, NASA POWER (validation).

**Total hardware and API cost: Rs 0** (no physical sensors, 100% free open-access APIs and cloud hosting).

## Progress
**Phase 1 (done):** 3D atmospheric and satellite chemical pipeline for Pune: 3x3 ERA5 NetCDF grid, 10m + 100m wind vectors, inversion modeling (20-1200 m), live CAMS SO2 and NO2 feeds.

**Phase 2 (next): Trajectory and Attribution**
- 2D plume tracing (interpolate 100m winds across Pune)
- Chemical weighting (score spikes using CAMS SO2 ratios)
- MIDC geofencing (rank Chakan and Pimpri-Chinchwad overlap)

**Phase 3 (final): Live Web App and Validation**
- Flask web portal (interactive map attribution app)
- Real-time pipeline (fuse historical and forecast wind feeds)
- Cross-validation with NASA POWER data

## Limitations and Mitigation
ERA5 is a coarse grid and CAMS SO2 is model-based, so we report **ranked probabilities of MIDC clusters**, not an exact factory. Trajectories are cross-validated with NASA POWER.

## Four-Stage Pipeline Architecture

1. openaq_fetch.py
2. fetch_atmosphere.py
3. trajectory.py
4. app.py

## Setup Instructions

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py
