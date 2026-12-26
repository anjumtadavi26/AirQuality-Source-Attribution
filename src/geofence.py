
"""Geographical attribution of air-pollution back trajectories."""

import json
from datetime import datetime
from pathlib import Path

from shapely.geometry import LineString, Point, shape

from src.schemas import AttributionScore, TrajectoryResult


DEFAULT_GEOFENCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data" / "geofences" / "pune_midc.geojson"
)


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate distance between two geographic coordinates."""
    from math import radians, sin, cos, asin, sqrt

    lat1, lon1, lat2, lon2 = map(
        radians, [lat1, lon1, lat2, lon2]
    )
    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 6371 * 2 * asin(sqrt(a))


class GeofenceEngine:
    """Scores trajectory overlap with industrial-zone polygons."""

    def __init__(self, geojson_path=DEFAULT_GEOFENCE_PATH):
        self.geojson_path = Path(geojson_path)
        self.zones = self._load_zones()

    def _load_zones(self):
        if not self.geojson_path.exists():
            raise FileNotFoundError(
                f"MIDC GeoJSON not found: {self.geojson_path}"
            )

        with self.geojson_path.open(encoding="utf-8") as file:
            data = json.load(file)

        if data.get("type") != "FeatureCollection":
            raise ValueError("Expected a GeoJSON FeatureCollection.")

        zones = []

        for feature in data.get("features", []):
            geometry = shape(feature["geometry"])
            properties = feature.get("properties", {})
            name = properties.get("name") or properties.get("zone_name")

            if not name:
                raise ValueError("Every zone needs a name or zone_name property.")

            if geometry.geom_type not in ("Polygon", "MultiPolygon"):
                raise ValueError(f"Invalid geometry for zone: {name}")

            if not geometry.is_valid:
                raise ValueError(f"Invalid polygon geometry: {name}")

            zones.append((name, geometry))

        return zones

    def score_trajectory(
        self,
        trajectory: TrajectoryResult,
        chemical_confidence=None,
    ):
        """Return zones ranked by geometric trajectory overlap."""

        points = trajectory.points
        times = trajectory.times

        if len(points) != len(times):
            raise ValueError("Trajectory points and times must have equal lengths.")

        if len(points) < 2:
            return []

        total_minutes = sum(
            abs((times[i + 1] - times[i]).total_seconds()) / 60
            for i in range(len(times) - 1)
        )

        if total_minutes <= 0:
            return []

        results = []

        for zone_name, polygon in self.zones:
            residence = 0.0
            entry_time = None
            exit_time = None
            minimum_distance = float("inf")

            centroid = polygon.centroid
            centroid_lon, centroid_lat = centroid.x, centroid.y

            for lat, lon, _ in points:
                distance = haversine_km(
                    lat, lon, centroid_lat, centroid_lon
                )
                minimum_distance = min(minimum_distance, distance)

            for i in range(len(points) - 1):
                lat1, lon1, _ = points[i]
                lat2, lon2, _ = points[i + 1]

                segment = LineString([
                    (lon1, lat1),
                    (lon2, lat2),
                ])

                duration = abs(
                    (times[i + 1] - times[i]).total_seconds()
                ) / 60

                if segment.length == 0:
                    fraction = 1.0 if polygon.covers(
                        Point(lon1, lat1)
                    ) else 0.0
                else:
                    fraction = (
                        segment.intersection(polygon).length
                        / segment.length
                    )

                if fraction > 0:
                    residence += duration * fraction

                    if entry_time is None:
                        entry_time = times[i]
                    exit_time = times[i + 1]

            ensemble_paths = trajectory.ensemble_paths
            if ensemble_paths:
                hits = sum(
                    1 for path in ensemble_paths
                    if len(path) >= 2
                    and any(
                        polygon.intersects(
                            LineString([(lon, lat) for lat, lon in path])
                        )
                        for _ in [0]
                    )
                )
                hit_fraction = hits / len(ensemble_paths)
            else:
                hit_fraction = None

            score = min(residence / total_minutes, 1.0)

            results.append(
                AttributionScore(
                    zone_name=zone_name,
                    residence_minutes=round(residence, 2),
                    proximity_km=round(minimum_distance, 3),
                    chemical_confidence=chemical_confidence,
                    ensemble_hit_fraction=hit_fraction,
                    entry_time=entry_time,
                    exit_time=exit_time,
                    score=round(score, 4),
                )
            )

        return sorted(results, key=lambda item: item.score, reverse=True)
