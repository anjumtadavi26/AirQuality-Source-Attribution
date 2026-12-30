# AeroSense – Air Quality Source Attribution Pipeline

**B.Tech CS-AI Capstone Project**

Tracing urban pollution spikes backward to industrial emission corridors across Pune, Maharashtra.

## Team

| Roll No. | Name | Responsibility |
|---|---|---|
| 135 | Ameya Ahuja | Trajectory Modelling & Interactive Map Integration |
| 136 | Anant Chaturvedi (Group Leader) | Atmospheric Grid & Streamlit Backend Integration |
| 137 | Anjum Tadavi | GitHub Repository, Documentation & QA Coordination |
| 138 | Ankita Shinde | MIDC Geofencing & Pune Case Studies |
| 139 | Anshul Jaiswal | OpenAQ Ingestion & Batch Processing |

## Problem Statement

Existing air quality monitoring stations report local pollution levels but provide limited information about the origin and movement of pollution. They cannot independently distinguish industrial emissions from other pollution sources.

## Our Solution

AeroSense is an atmospheric back-trajectory and source-attribution pipeline that traces urban pollution spikes toward potential industrial emission corridors.

The system combines air-quality observations, atmospheric wind data, trajectory modelling and industrial geofencing to identify potential pollution source regions.

## Key Features

- **OpenAQ Integration:** Collects air-quality observations.
- **Atmospheric Grid:** Uses atmospheric wind data for trajectory modelling.
- **Backward Trajectory:** Estimates the possible movement of air masses.
- **Ensemble Modelling:** Uses multiple trajectory paths to represent uncertainty.
- **MIDC Geofencing:** Identifies potential industrial zones along the trajectory.
- **Chemical Fingerprinting:** Uses pollutant ratios for source attribution.
- **Offline/Demo Mode:** Supports demonstrations without an active internet connection.
- **Interactive Dashboard:** Displays monitoring stations, trajectory information and attribution results.

## Technology Stack

- Python
- Streamlit
- OpenAQ
- NumPy
- SciPy
- xarray
- netCDF4
- GeoPandas
- Shapely
- Matplotlib
- Git and GitHub

## System Architecture

1. **Data Ingestion:** Retrieves air-quality observations through OpenAQ.
2. **Atmospheric Data Processing:** Processes atmospheric wind and meteorological information.
3. **Trajectory Modelling:** Calculates backward air-mass trajectories and ensemble paths.
4. **Geofencing:** Checks trajectory intersections with MIDC industrial zones.
5. **Source Attribution:** Analyses potential source regions and chemical fingerprints.
6. **Dashboard:** Presents the results through a Streamlit interface.

## Project Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd AirQuality-Source-Attribution
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

**Activate on Windows:**

```bash
venv\Scripts\activate
```

**Activate on Linux/macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Dashboard

Run the following command from the project root directory:

```bash
streamlit run app.py
```

## Batch Processing

Batch processing is handled by the project's batch runner module.

The exact command-line options and execution instructions will be documented after the batch runner interface is finalized and integrated.

## Dashboard Components

- Monitoring station locations
- Backward trajectory and ensemble corridor
- MIDC industrial-zone polygons
- Ranked source-attribution results
- Chemical fingerprinting ratios
- Offline/Demo mode

## Validation

The project includes saved HYSPLIT benchmark comparison outputs for trajectory validation.

Benchmark resources are maintained in:

```text
data/benchmarks/
```

These include comparison charts, summary tables and benchmark metadata.

## Project Status

The project is under active development.

Current work focuses on integrating the data-ingestion pipeline, atmospheric processing, trajectory modelling, geofencing, source attribution and the Streamlit dashboard.

## Disclaimer

The identified industrial zones represent potential pollution source regions based on available observations and modelled atmospheric trajectories. They should not be interpreted as definitive proof of emissions from a particular facility.
