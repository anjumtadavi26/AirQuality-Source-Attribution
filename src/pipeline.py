"""Glue helpers connecting atmosphere data, chemical fingerprinting, and batch scoring (Anant)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import xarray as xr

from src.fetch_atmosphere import get_atmosphere_for_spike
from src.fingerprinting import attach_tracers_from_dataset, fingerprint_from_spike
from src.schemas import SpikeEvent, TrajectoryResult


def make_spike_fingerprint_fn(
    lookback_hours: int = 48,
    cache_dir: Path | str = Path("data/cache"),
    use_cache: bool = True,
    offline: bool = False,
):
    """Return a fingerprint_fn(spike, trajectory) -> Optional[float] backed by cached grids."""
    ds_cache: dict[str, Optional[xr.Dataset]] = {}

    def _fingerprint(spike: SpikeEvent, trajectory: Optional[TrajectoryResult] = None) -> Optional[float]:
        peak_dt: datetime = spike.peak_time
        day_key = peak_dt.strftime("%Y-%m-%d")

        if day_key not in ds_cache:
            try:
                res = get_atmosphere_for_spike(
                    spike_time=peak_dt,
                    lookback_hours=lookback_hours,
                    save_path=None,
                    use_cache=use_cache,
                    cache_dir=cache_dir,
                    offline=offline,
                )
                ds_cache[day_key] = res.get("dataset")
            except Exception:
                ds_cache[day_key] = None

        ds = ds_cache[day_key]
        if ds is not None:
            attach_tracers_from_dataset(spike, ds)

        return fingerprint_from_spike(spike, trajectory=trajectory)

    return _fingerprint
