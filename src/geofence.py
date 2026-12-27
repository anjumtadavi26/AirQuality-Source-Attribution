
"""
AeroSense - MIDC Geofence Attribution Engine

Loads official MIDC GeoJSON boundaries and evaluates
backward air-pollution trajectories against industrial zones.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from math import radians, sin, cos, asin, sqrt

from shapely.geometry import LineString, Point, shape

from src.schemas import AttributionScore, TrajectoryResult


DEFAULT_GEOFENCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "geofences"
    / "pune_midc.geojson"
)


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate geographic distance in kilometres."""

    lat1, lon1, lat2, lon2 = map(
        radians, [lat1, lon1, lat2, lon2]
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    )

    return 6371 * 2 * asin(sqrt(a))


def _interpolate_time(start, end, fraction):
    """Interpolate a datetime along a trajectory segment."""

    return start + (end - start) * fraction


def _extract_line_parts(geometry):
    """Extract line components from a Shapely intersection."""

    if geometry.is_empty:
        return []

    if geometry.geom_type == "LineString":
        return [geometry] if geometry.length > 0 else []

    if geometry.geom_type in ("MultiLineString", "GeometryCollection"):
        parts = []

        for component in geometry.geoms:
            parts.extend(_extract_line_parts(component))

        return parts

    return []


class GeofenceEngine:
    """Evaluate trajectory intersections with MIDC industrial zones."""

    def __init__(self, geojson_path=DEFAULT_GEOFENCE_PATH):

        self.geojson_path = Path(geojson_path)
        self.zones = self._load_zones()

    def _load_zones(self):
        """Load and validate MIDC polygon boundaries."""

        if not self.geojson_path.exists():
            raise FileNotFoundError(
                f"MIDC GeoJSON not found: {self.geojson_path}"
            )

        with self.geojson_path.open(
            encoding="utf-8-sig"
        ) as file:
            data = json.load(file)

        if data.get("type") != "FeatureCollection":
            raise ValueError(
                "Expected a GeoJSON FeatureCollection."
            )

        zones = []

        for feature in data.get("features", []):

            if not feature.get("geometry"):
                raise ValueError("Feature has no geometry.")

            geometry = shape(feature["geometry"])
            properties = feature.get("properties", {})

            name = (
                properties.get("name")
                or properties.get("zone_name")
                or properties.get("IA_NAME")
            )

            if not name:
                raise ValueError(
                    "Every MIDC feature must have a name."
                )

            if geometry.geom_type not in (
                "Polygon",
                "MultiPolygon",
            ):
                raise ValueError(
                    f"Invalid geometry type for {name}: "
                    f"{geometry.geom_type}"
                )

            if not geometry.is_valid or geometry.is_empty:
                raise ValueError(
                    f"Invalid polygon geometry: {name}"
                )

            zones.append((name, geometry))

        if not zones:
            raise ValueError("No MIDC zones found in GeoJSON.")

        return zones

    def score_trajectory(
        self,
        trajectory: TrajectoryResult,
        chemical_confidence=None,
    ):
        """
        Calculate geometric attribution scores.

        Returns:
            List[AttributionScore], sorted by descending score.

        Note:
            Scores represent geometric residence fractions,
            not confirmed pollution-source probabilities.
        """

        points = trajectory.points
        times = trajectory.times

        if len(points) != len(times):
            raise ValueError(
                "Trajectory points and times must have equal lengths."
            )

        if len(points) < 2:
            return []

        # Calculate total trajectory duration.
        total_minutes = sum(
            abs(
                (times[i + 1] - times[i]).total_seconds()
            ) / 60
            for i in range(len(times) - 1)
        )

        if total_minutes <= 0:
            return []

        results = []

        for zone_name, polygon in self.zones:

            residence_minutes = 0.0
            entry_time = None
            exit_time = None
            minimum_distance = float("inf")

            # Calculate distance from trajectory points
            # to the zone centroid.
            centroid = polygon.centroid
            centroid_lon = centroid.x
            centroid_lat = centroid.y

            for lat, lon, _ in points:

                distance = haversine_km(
                    lat,
                    lon,
                    centroid_lat,
                    centroid_lon,
                )

                minimum_distance = min(
                    minimum_distance,
                    distance,
                )

            # Evaluate every consecutive trajectory segment.
            for i in range(len(points) - 1):

                lat1, lon1, _ = points[i]
                lat2, lon2, _ = points[i + 1]

                time1 = times[i]
                time2 = times[i + 1]

                duration_minutes = abs(
                    (time2 - time1).total_seconds()
                ) / 60

                segment = LineString([
                    (lon1, lat1),
                    (lon2, lat2),
                ])

                # Special case: stationary trajectory segment.
                if segment.length == 0:

                    if polygon.covers(Point(lon1, lat1)):

                        residence_minutes += duration_minutes

                        segment_start = min(time1, time2)
                        segment_end = max(time1, time2)

                        if entry_time is None or segment_start < entry_time:
                            entry_time = segment_start

                        if exit_time is None or segment_end > exit_time:
                            exit_time = segment_end

                    continue

                intersection = segment.intersection(polygon)

                line_parts = _extract_line_parts(intersection)

                if not line_parts:
                    continue

                # Find the portion of the trajectory
                # actually lying inside the polygon.
                segment_entry_fraction = float("inf")
                segment_exit_fraction = float("-inf")

                for part in line_parts:

                    coordinates = list(part.coords)

                    for coordinate in coordinates:

                        projected_distance = segment.project(
                            Point(coordinate)
                        )

                        fraction = (
                            projected_distance / segment.length
                        )

                        segment_entry_fraction = min(
                            segment_entry_fraction,
                            fraction,
                        )

                        segment_exit_fraction = max(
                            segment_exit_fraction,
                            fraction,
                        )

                if segment_exit_fraction <= segment_entry_fraction:
                    continue

                fraction_inside = (
                    segment_exit_fraction
                    - segment_entry_fraction
                )

                residence_minutes += (
                    duration_minutes * fraction_inside
                )

                # Convert the intersection fractions
                # into actual timestamps.
                t_a = _interpolate_time(
                    time1,
                    time2,
                    segment_entry_fraction,
                )

                t_b = _interpolate_time(
                    time1,
                    time2,
                    segment_exit_fraction,
                )

                # Store chronological entry and exit times.
                segment_start = min(t_a, t_b)
                segment_end = max(t_a, t_b)

                if entry_time is None or segment_start < entry_time:
                    entry_time = segment_start

                if exit_time is None or segment_end > exit_time:
                    exit_time = segment_end

            # Calculate ensemble hit fraction.
            ensemble_paths = trajectory.ensemble_paths

            if ensemble_paths:

                hits = 0

                for path in ensemble_paths:

                    if len(path) < 2:
                        continue

                    ensemble_line = LineString([
                        (lon, lat) for lat, lon in path
                    ])

                    if ensemble_line.intersects(polygon):
                        hits += 1

                ensemble_hit_fraction = (
                    hits / len(ensemble_paths)
                )

            else:
                ensemble_hit_fraction = None

            # Geometric score: fraction of total trajectory
            # duration spent inside this industrial zone.
            score = min(
                residence_minutes / total_minutes,
                1.0,
            )

            results.append(
                AttributionScore(
                    zone_name=zone_name,
                    residence_minutes=round(
                        residence_minutes, 2
                    ),
                    proximity_km=round(
                        minimum_distance, 3
                    ),
                    chemical_confidence=chemical_confidence,
                    ensemble_hit_fraction=(
                        round(ensemble_hit_fraction, 4)
                        if ensemble_hit_fraction is not None
                        else None
                    ),
                    entry_time=entry_time,
                    exit_time=exit_time,
                    score=round(score, 4),
                )
            )

        return sorted(
            results,
            key=lambda item: item.score,
            reverse=True,
        )
