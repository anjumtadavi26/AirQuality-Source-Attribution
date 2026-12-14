"""Pune MIDC geofencing + trajectory attribution metrics (Anshul).

Consumes data/geofences/pune_midc.geojson (Ankita). Each feature needs a ``name``
property. Geometry is checked/repaired on load, indexed with shapely.STRtree, and
all metric computations run in UTM 43N (EPSG:32643, metres) so lengths are valid.

Metrics per zone
  residence_minutes     time the parcel spent inside the polygon. Each trajectory
                        segment contributes (length inside polygon / segment length)
                        x segment duration, so partial segments are handled.
  proximity_km          min haversine distance, trajectory point -> zone centroid
  proximity_euclid_km   same, planar distance in UTM
  ensemble_hit_fraction share of ensemble members whose path touches the polygon
  score                 0..1 ranking score (see ZoneScorer weights)
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
from shapely import make_valid
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from src.schemas import AttributionScore, TrajectoryResult

METRIC_CRS = "EPSG:32643"
EARTH_R_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * math.asin(math.sqrt(a))


class GeofenceEngine:
    # spatial score = W_RES * residence share + W_ENS * ensemble hit share + W_PROX * exp(-d / PROX_SCALE_KM)
    W_RES, W_ENS, W_PROX, PROX_SCALE_KM = 0.5, 0.3, 0.2, 15.0

    def __init__(self, geojson_path: str | Path, name_field: str = "name"):
        gdf = gpd.read_file(geojson_path)
        if gdf.empty:
            raise ValueError(f"No features in {geojson_path}")
        if name_field not in gdf.columns:
            raise ValueError(f"GeoJSON features need a '{name_field}' property; found {list(gdf.columns)}")
        gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")
        gdf["geometry"] = gdf.geometry.apply(lambda g: g if g.is_valid else make_valid(g))
        self.names: List[str] = gdf[name_field].astype(str).tolist()
        self.geoms_ll = gdf.geometry.tolist()
        proj = gdf.to_crs(METRIC_CRS)
        self.geoms = proj.geometry.tolist()
        self.tree = STRtree(self.geoms)
        self.centroids_proj = [g.centroid for g in self.geoms]
        cll = proj.geometry.centroid.to_crs("EPSG:4326")
        self.centroids_ll = [(p.y, p.x) for p in cll]
        self._tf = _transformer()

    # ------------------------------------------------------------ helpers
    def _project(self, lat: float, lon: float) -> Tuple[float, float]:
        return self._tf.transform(lon, lat)

    def _line(self, latlon: Sequence[Tuple[float, float]]) -> LineString:
        pts = [self._project(la, lo) for la, lo in latlon]
        return LineString(pts if len(pts) > 1 else pts * 2)

    def zones_at(self, lat: float, lon: float) -> List[str]:
        """Point-in-polygon lookup (e.g. 'is the receptor inside an estate?')."""
        p = Point(self._project(lat, lon))
        return [self.names[i] for i in self.tree.query(p, predicate="within")]

    # ------------------------------------------------------------ scoring
    def score_trajectory(self, traj: TrajectoryResult) -> List[AttributionScore]:
        times = list(traj.times)
        ll = [(p[0], p[1]) for p in traj.points]
        n = len(ll)
        if n < 2 or len(times) != n:
            raise ValueError("Trajectory needs >=2 points and one timestamp per point")
        xy = [self._project(la, lo) for la, lo in ll]
        total_min = abs((times[-1] - times[0]).total_seconds()) / 60.0

        residence = [0.0] * len(self.geoms)
        entry: List[Optional[datetime]] = [None] * len(self.geoms)
        exit_: List[Optional[datetime]] = [None] * len(self.geoms)
        for k in range(n - 1):
            dt_min = abs((times[k + 1] - times[k]).total_seconds()) / 60.0
            seg = LineString([xy[k], xy[k + 1]])
            if seg.length == 0:
                seg = Point(xy[k])
            for i in self.tree.query(seg, predicate="intersects"):
                if seg.geom_type == "Point":
                    frac = 1.0
                else:
                    frac = min(1.0, self.geoms[i].intersection(seg).length / seg.length)
                if frac <= 0:
                    continue
                residence[i] += frac * dt_min
                t0, t1 = sorted((times[k], times[k + 1]))
                entry[i] = t0 if entry[i] is None else min(entry[i], t0)
                exit_[i] = t1 if exit_[i] is None else max(exit_[i], t1)

        ens_lines = [self._line(p) for p in traj.ensemble_paths if len(p) >= 2]
        results = []
        for i, name in enumerate(self.names):
            c = self.centroids_proj[i]
            eucl = min(math.hypot(x - c.x, y - c.y) for x, y in xy) / 1000.0
            hav = min(haversine_km(la, lo, *self.centroids_ll[i]) for la, lo in ll)
            hit = (sum(self.geoms[i].intersects(l) for l in ens_lines) / len(ens_lines)
                   if ens_lines else None)
            res_share = min(1.0, residence[i] / total_min) if total_min else 0.0
            prox = math.exp(-hav / self.PROX_SCALE_KM)
            if hit is None:  # no ensemble: drop that term and renormalise the other two weights
                score = (self.W_RES * res_share + self.W_PROX * prox) / (self.W_RES + self.W_PROX)
            else:
                score = self.W_RES * res_share + self.W_ENS * hit + self.W_PROX * prox
            results.append(AttributionScore(
                zone_name=name, residence_minutes=round(residence[i], 2),
                proximity_km=round(hav, 3), proximity_euclid_km=round(eucl, 3),
                ensemble_hit_fraction=None if hit is None else round(hit, 3),
                entry_time=entry[i], exit_time=exit_[i], score=round(float(score), 4)))
        return sorted(results, key=lambda s: s.score, reverse=True)


def _transformer():
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
