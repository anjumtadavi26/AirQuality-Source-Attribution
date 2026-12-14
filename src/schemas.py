"""Shared data contracts across AeroSense modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Tuple

LatLon = Tuple[float, float]
LatLonAlt = Tuple[float, float, float]


@dataclass
class SpikeEvent:
    station_id: str
    station_name: str
    pollutant: str
    peak_time: datetime
    baseline_value: float
    spike_value: float
    lat: float
    lon: float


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


@dataclass
class AttributionScore:
    zone_name: str
    residence_minutes: float
    proximity_km: float
    proximity_euclid_km: float = 0.0
    ensemble_hit_fraction: Optional[float] = None
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    chemical_confidence: Optional[float] = None
    score: float = 0.0
