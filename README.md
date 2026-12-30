AeroSense – Air Quality Source Attribution Pipeline

B.Tech CS-AI Capstone Project

Tracing urban pollution spikes backward to industrial emission corridors across Pune, Maharashtra.

Team

Roll| Name| Responsibility
135| Ameya Ahuja| Trajectory Modelling & Interactive Map Integration
136| Anant Chaturvedi (Group Leader)| Atmospheric Grid & Streamlit Backend Integration
137| Anjum Tadavi| GitHub Repository, Documentation & QA Coordination
138| Ankita Shinde| MIDC Geofencing & Pune Case Studies
139| Anshul Jaiswal| OpenAQ Ingestion & Batch Processing

Problem Statement

Existing air quality monitoring stations report local pollution levels but provide limited information about the origin and movement of pollution. They cannot independently distinguish industrial emissions from other pollution sources.

Our Solution

AeroSense is an atmospheric back-trajectory and source-attribution pipeline that traces urban pollution spikes toward potential upwind industrial emission corridors.

Key Workflow

1. Urban Sensor Trigger: OpenAQ detects local PM2.5 spikes.
2. Atmospheric Data: ERA5 wind fields and CAMS atmospheric tracers provide environmental inputs.
3. Back-Trajectory Modelling: Atmospheric movement is traced backward using wind data.
4. Industrial Attribution: Trajectory corridors are compared with MIDC industrial geofences.
5. Visualization: A Streamlit dashboard displays trajectory paths, industrial zones and ranked attribution results.

Key Features

- 3D atmospheric wind modelling using 10m and 100m wind vectors.
- Backward trajectory modelling.
- 9-member ensemble trajectory visualization.
- GeoJSON trajectory corridor export.
- MIDC industrial geofencing.
- Chemical fingerprinting and plume classification.
- Ranked industrial source-zone attribution.
- Offline / Demo Mode for demonstrations and viva.
- NOAA HYSPLIT benchmark validation.

Pipeline Architecture

OpenAQ Sensor Data
       |
       v
openaq_fetch.py
       |
       v
fetch_atmosphere.py
       |
       v
trajectory.py
       |
       v
batch_runner.py
       |
       v
fingerprinting.py
       |
       v
geofence.py
       |
       v
pipeline.py
       |
       v
Streamlit Dashboard (app.py)

Tech Stack

Programming: Python

Dashboard: Streamlit

Visualization: Folium / PyDeck, GeoJSON

Scientific Computing: NumPy, SciPy, xarray, netCDF4, Matplotlib

Geospatial Processing: GeoPandas

Data Sources: OpenAQ, ECMWF ERA5, Copernicus CAMS, MPCB and MIDC datasets.

Validation: NOAA HYSPLIT benchmark datasets.

Project Structure

AirQuality-Source-Attribution/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── schemas.py
│   ├── openaq_fetch.py
│   ├── fetch_atmosphere.py
│   ├── trajectory.py
│   ├── batch_runner.py
│   ├── geofence.py
│   ├── fingerprinting.py
│   └── pipeline.py
│
├── data/
│   ├── benchmarks/
│   ├── fixtures/
│   └── geofences/
│
├── docs/
└── tests/

Note: The project structure represents the planned integrated modules; verify the actual files on the main branch before finalizing.

Setup Instructions

1. Clone the repository

git clone <repository-url>
cd AirQuality-Source-Attribution

2. Create a virtual environment

python -m venv venv

Activate on Windows:

venv\Scripts\activate

Activate on Linux/macOS:

source venv/bin/activate

3. Install dependencies

python -m pip install -r requirements.txt

4. Run the Streamlit Dashboard

streamlit run app.py

CLI Usage

The batch-processing CLI is handled through the batch runner module. Confirm the available command-line arguments using the implemented "batch_runner.py" interface before running batch analysis.

Dashboard Components

The Streamlit dashboard is designed to provide:

- Monitoring station selection.
- Backward trajectory and 9-member ensemble hull.
- MIDC industrial polygon map layers.
- Ranked source-zone attribution table.
- Chemical ratios and plume classification using "classify_plume()".
- Offline / Demo Mode for offline demonstrations.

Offline / Demo Mode

The dashboard supports an offline demonstration workflow using cached or demonstration data.

This allows the application to be presented during viva even when an internet connection is unavailable.

Validation

The trajectory model is benchmarked against NOAA HYSPLIT reference results.

Available benchmark artifacts include:

- "hysplit_comparison_hero.png"
- "hysplit_comparison_grid.png"
- "hysplit_summary_table.md"
- "hysplit_summary_table.csv"
- "hysplit_benchmark_summary.json"

Limitations

ERA5 atmospheric data has limited spatial resolution, while CAMS chemical tracer data is model-based. Therefore, AeroSense provides ranked potential industrial source zones rather than claiming an exact factory-level source.

Project Status

The project is being developed in multiple phases:

- Phase 1: Atmospheric data ingestion and wind-field modelling.
- Phase 2: Back-trajectory modelling, ensemble generation and industrial geofencing.
- Phase 3: Chemical fingerprinting, source attribution and Streamlit dashboard integration.
- Validation: NOAA HYSPLIT benchmarking and offline demonstration testing.

Expected Outcome

An interactive dashboard that helps analyze pollution spikes, visualize atmospheric movement and identify potential industrial source corridors around Pune.

---

AeroSense – Tracing Pollution Back to Its Potential Source.
