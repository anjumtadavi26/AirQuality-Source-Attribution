"""Shared data contracts across AeroSense modules."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

LatLon = Tuple[float, float]
LatLonAlt = Tuple[float, float, float]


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
class TrajectoryPoint:
    timestamp: datetime
    lat: float
    lon: float
    level_hpa: float = 925.0
    u: Optional[float] = None
    v: Optional[float] = None
    w: Optional[float] = None


@dataclass
class TrajectoryResult:
    times: List[datetime]
    points: List[LatLonAlt]
    ensemble_paths: List[List[LatLon]] = field(default_factory=list)
    ensemble_bounds: Optional[dict] = None


@dataclass
class AttributionScore:
    zone_name: str
    residence_minutes: float
    proximity_km: float
    chemical_confidence: Optional[float] = None
    proximity_euclid_km: Optional[float] = None
    ensemble_hit_fraction: Optional[float] = None
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    score: float = 0.0
