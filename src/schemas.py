"""INTERFACE STUB of src/schemas.py (owned by Anjum).

Anshul's modules only rely on the fields below. When Anjum's frozen schema lands,
replace this file; keep field names or adjust the import sites in
openaq_fetch.py / geofence.py / batch_runner.py.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple


@dataclass
class SpikeEvent:
    station_id: str
    station_name: str
    pollutant: str            # "pm25" | "pm10"
    peak_time: datetime       # tz-aware UTC
    baseline_value: float     # rolling 24 h mean preceding the peak (ug/m3)
    spike_value: float        # peak concentration (ug/m3)
    lat: float
    lon: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["peak_time"] = self.peak_time.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SpikeEvent":
        d = dict(d)
        d["peak_time"] = datetime.fromisoformat(d["peak_time"])
        return cls(**d)


@dataclass
class TrajectoryResult:
    times: List[datetime]                         # receptor time first, then going back
    points: List[Tuple[float, float, float]]      # (lat, lon, pressure_hPa)
    ensemble_paths: List[List[Tuple[float, float]]] = field(default_factory=list)  # [(lat, lon), ...]
    ensemble_bounds: Optional[dict] = None


@dataclass
class AttributionScore:
    zone_name: str
    residence_minutes: float
    proximity_km: float                  # min haversine distance to zone centroid
    chemical_confidence: Optional[float] = None
    proximity_euclid_km: Optional[float] = None
    ensemble_hit_fraction: Optional[float] = None
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    score: float = 0.0                   # geometric attribution score, 0..1
