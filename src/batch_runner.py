"""Unattended multi-station attribution batch (Anshul).

For every station: detect spikes in [start, end] -> back-trajectory -> geofence
scoring -> optional chemical confidence -> one ranked row per spike in
attribution_summary.parquet. A failure on one station/spike is recorded
(status="error") and never stops the batch.

CLI:  python -m src.batch_runner --start 2026-12-02 --end 2026-12-03 --offline --demo
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import pandas as pd

from src.geofence import GeofenceEngine
from src.openaq_fetch import OpenAQClient, Station, fetch_spikes, list_stations
from src.schemas import SpikeEvent, TrajectoryResult

log = logging.getLogger(__name__)

TrajectoryFn = Callable[[SpikeEvent, int], TrajectoryResult]
FingerprintFn = Callable[[SpikeEvent, TrajectoryResult], Optional[float]]
CHEM_WEIGHT = 0.3  # final = (1-w)*geometric + w*chemical, when chemistry is available

COLUMNS = ["station_name", "station_id", "spike_time", "pollutant", "spike_value", "baseline_value",
           "top_zone", "residence_hours", "proximity_km", "ensemble_hit_fraction",
           "chemical_confidence", "attribution_score", "top3_zones", "status", "error"]


def default_trajectory_fn() -> TrajectoryFn:
    """Ameya's engine. Expected: run_trajectory(spike: SpikeEvent, lookback_hours: int) -> TrajectoryResult."""
    from src.trajectory import run_trajectory  # noqa: WPS433 (late import keeps batch importable offline)
    return run_trajectory


def demo_trajectory_fn(spike: SpikeEvent, lookback_hours: int) -> TrajectoryResult:
    """Offline stand-in: constant 4 m/s north-westerly flow + 8 jittered ensemble members.
    For demos/tests only - real runs use src.trajectory."""
    import random
    rng = random.Random(f"{spike.station_id}{spike.peak_time}")
    u, v = 2.8, 2.8  # m/s towards... back-trajectory moves upwind (from NE)
    times = [spike.peak_time - timedelta(hours=h) for h in range(lookback_hours + 1)]

    def path(du=0.0, dv=0.0, dlat=0.0, dlon=0.0):
        pts, la, lo = [], spike.lat + dlat, spike.lon + dlon
        for _ in times:
            pts.append((la, lo))
            la += (v + dv) * 3600 / 111_320
            lo += (u + du) * 3600 / (111_320 * 0.947)
        return pts
    main = path()
    ens = [path(du=rng.uniform(-.3, .3) * u, dv=rng.uniform(-.3, .3) * v,
                dlat=rng.choice([-.02, .02, 0]), dlon=rng.choice([-.02, .02, 0])) for _ in range(8)]
    return TrajectoryResult(times, [(la, lo, 925.0) for la, lo in main], ens)


def _row(station: Station, spike: Optional[SpikeEvent], **kw) -> dict:
    base = dict.fromkeys(COLUMNS)
    base.update(station_name=station.name, station_id=station.id, status="ok")
    if spike:
        base.update(spike_time=spike.peak_time, pollutant=spike.pollutant,
                    spike_value=spike.spike_value, baseline_value=spike.baseline_value)
    base.update(kw)
    return base


def run_batch(stations: Iterable[Station], start: datetime, end: datetime, geofence: GeofenceEngine,
              trajectory_fn: TrajectoryFn, lookback_hours: int = 24,
              fingerprint_fn: Optional[FingerprintFn] = None, client: Optional[OpenAQClient] = None,
              offline: bool = False, max_spikes_per_station: Optional[int] = None,
              out_path: Optional[Path | str] = None) -> pd.DataFrame:
    rows: List[dict] = []
    for st in stations:
        try:
            spikes = fetch_spikes(st, start, end, client=client, offline=offline)
        except Exception as e:  # noqa: BLE001 - one bad station must not kill the batch
            log.exception("Spike fetch failed for %s", st.name)
            rows.append(_row(st, None, status="error", error=f"fetch: {e}"))
            continue
        if max_spikes_per_station:  # keep the strongest relative spikes
            spikes = sorted(spikes, key=lambda s: s.spike_value / max(s.baseline_value, 1e-9),
                            reverse=True)[:max_spikes_per_station]
        for sp in spikes:
            try:
                traj = trajectory_fn(sp, lookback_hours)
                scores = geofence.score_trajectory(traj)
                chem = fingerprint_fn(sp, traj) if fingerprint_fn else None
                top = scores[0]
                final = top.score if chem is None else (1 - CHEM_WEIGHT) * top.score + CHEM_WEIGHT * chem
                rows.append(_row(
                    st, sp, top_zone=top.zone_name if (top.residence_minutes > 0 or (top.ensemble_hit_fraction or 0) > 0) else None,
                    residence_hours=round(top.residence_minutes / 60, 2), proximity_km=top.proximity_km,
                    ensemble_hit_fraction=top.ensemble_hit_fraction, chemical_confidence=chem,
                    attribution_score=round(final, 4), top3_zones=", ".join(s.zone_name for s in scores[:3])))
            except Exception as e:  # noqa: BLE001
                log.exception("Attribution failed for %s @ %s", st.name, sp.peak_time)
                rows.append(_row(st, sp, status="error", error=f"attribution: {e}"))

    df = pd.DataFrame(rows, columns=COLUMNS)
    if not df.empty:
        df["spike_time"] = pd.to_datetime(df["spike_time"], utc=True)
        df["_err"] = df["status"] != "ok"  # failures sink to the bottom
        df = df.sort_values(["_err", "attribution_score"], ascending=[True, False],
                            na_position="last").drop(columns="_err").reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))
    if out_path:
        out_path = Path(out_path); out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_parquet(out_path, index=False)
        except ImportError:
            df.to_csv(out_path.with_suffix(".csv"), index=False)
            log.warning("pyarrow missing; wrote CSV instead")
    return df


def main(argv=None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description="AeroSense multi-station attribution batch")
    ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
    ap.add_argument("--geojson", default="data/geofences/pune_midc.geojson")
    ap.add_argument("--stations", nargs="*", help="station names (substring match); default: all")
    ap.add_argument("--lookback", type=int, default=24)
    ap.add_argument("--offline", action="store_true", help="use data/fixtures only")
    ap.add_argument("--demo", action="store_true", help="use the constant-wind demo trajectory")
    ap.add_argument("--out", default="data/outputs/attribution_summary.parquet")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    utc = lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc)  # noqa: E731
    stations = list_stations(offline=a.offline)
    if a.stations:
        stations = [s for s in stations if any(q.lower() in s.name.lower() for q in a.stations)]
    df = run_batch(stations, utc(a.start), utc(a.end), GeofenceEngine(a.geojson),
                   demo_trajectory_fn if a.demo else default_trajectory_fn(), a.lookback,
                   offline=a.offline, out_path=a.out)
    print(df.drop(columns=["error"]).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
