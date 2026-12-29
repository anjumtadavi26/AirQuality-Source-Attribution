"""Chemical plume fingerprinting & diagnostic ratio scoring (Anant)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "config" / "chemical_rules.yaml"


def load_chemical_rules(rules_path: Path | str = DEFAULT_RULES_PATH) -> dict:
    path = Path(rules_path)
    if not path.exists():
        return {
            "thresholds": {
                "industrial_so2_no2_min": 0.80,
                "industrial_pm_ratio_min": 0.65,
                "vehicular_so2_no2_max": 0.25,
                "vehicular_co_no2_min": 8.0,
                "biomass_co_min": 300.0,
                "biomass_pm_ratio_min": 0.70,
            },
            "weights": {
                "industrial": 1.0,
                "biomass": 0.65,
                "vehicular": 0.20,
                "default_unknown": 0.35,
            },
        }
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def safe_ratio(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    if numerator is None or denominator is None:
        return None
    if denominator <= 1e-9:
        return None
    return float(numerator) / float(denominator)


def classify_plume(
    so2: Optional[float],
    no2: Optional[float],
    co: Optional[float] = None,
    pm25: Optional[float] = None,
    pm10: Optional[float] = None,
    rules: Optional[dict] = None,
) -> Tuple[str, float, Dict[str, Optional[float]]]:
    """Classify dominant plume signature and return (label, score_0_to_1, ratios)."""
    cfg = rules or load_chemical_rules()
    th = cfg.get("thresholds", {})
    wt = cfg.get("weights", {})

    so2_no2 = safe_ratio(so2, no2)
    co_no2 = safe_ratio(co, no2)
    pm_ratio = safe_ratio(pm25, pm10)

    ratios = {
        "so2_to_no2": round(so2_no2, 4) if so2_no2 is not None else None,
        "co_to_no2": round(co_no2, 4) if co_no2 is not None else None,
        "pm25_to_pm10": round(pm_ratio, 4) if pm_ratio is not None else None,
    }

    ind_so2_min = float(th.get("industrial_so2_no2_min", 0.80))
    ind_pm_min = float(th.get("industrial_pm_ratio_min", 0.65))
    veh_so2_max = float(th.get("vehicular_so2_no2_max", 0.25))
    veh_co_min = float(th.get("vehicular_co_no2_min", 8.0))
    bio_co_min = float(th.get("biomass_co_min", 300.0))
    bio_pm_min = float(th.get("biomass_pm_ratio_min", 0.70))

    if so2_no2 is not None and so2_no2 >= ind_so2_min and (pm_ratio is None or pm_ratio >= ind_pm_min):
        return "industrial_combustion", float(wt.get("industrial", 1.0)), ratios

    if (
        co is not None
        and co >= bio_co_min
        and (pm_ratio is not None and pm_ratio >= bio_pm_min)
        and (so2_no2 is None or so2_no2 < ind_so2_min)
    ):
        return "biomass_burning", float(wt.get("biomass", 0.65)), ratios

    if (so2_no2 is not None and so2_no2 <= veh_so2_max) or (co_no2 is not None and co_no2 >= veh_co_min):
        return "vehicular_traffic", float(wt.get("vehicular", 0.20)), ratios

    return "mixed_or_unclassified", float(wt.get("default_unknown", 0.35)), ratios


def score_chemical_fingerprint(
    so2: Optional[float],
    no2: Optional[float],
    co: Optional[float] = None,
    pm25: Optional[float] = None,
    pm10: Optional[float] = None,
    rules: Optional[dict] = None,
) -> float:
    """Return clamped [0.0, 1.0] chemical attribution confidence score."""
    _, score, _ = classify_plume(so2=so2, no2=no2, co=co, pm25=pm25, pm10=pm10, rules=rules)
    return max(0.0, min(1.0, float(score)))


def fingerprint_from_spike(spike, trajectory=None, rules: Optional[dict] = None) -> Optional[float]:
    """Compute chemical fingerprint score from available tracer fields on a spike or dict."""
    if isinstance(spike, dict):
        so2 = spike.get("so2")
        no2 = spike.get("no2")
        co = spike.get("co")
        pollutant = str(spike.get("pollutant", "")).lower()
        spike_val = spike.get("spike_value")
        pm25 = spike.get("pm25") if spike.get("pm25") is not None else (spike_val if pollutant == "pm25" else None)
        pm10 = spike.get("pm10") if spike.get("pm10") is not None else (spike_val if pollutant == "pm10" else None)
    else:
        so2 = getattr(spike, "so2", None)
        no2 = getattr(spike, "no2", None)
        co = getattr(spike, "co", None)
        pollutant = str(getattr(spike, "pollutant", "")).lower()
        spike_val = getattr(spike, "spike_value", None)
        raw_pm25 = getattr(spike, "pm25", None)
        raw_pm10 = getattr(spike, "pm10", None)
        pm25 = raw_pm25 if raw_pm25 is not None else (spike_val if pollutant == "pm25" else None)
        pm10 = raw_pm10 if raw_pm10 is not None else (spike_val if pollutant == "pm10" else None)

    if so2 is None and no2 is None and co is None and pm25 is None and pm10 is None:
        return None
    return score_chemical_fingerprint(so2=so2, no2=no2, co=co, pm25=pm25, pm10=pm10, rules=rules)


def attach_tracers_from_dataset(spike, ds) -> object:
    """Populate optional tracer attributes (so2, no2, co, pm25, pm10) from an xarray Dataset."""
    if ds is None or "time" not in getattr(ds, "coords", {}):
        return spike

    target_ts = spike.get("peak_time") if isinstance(spike, dict) else getattr(spike, "peak_time", None)
    if target_ts is None:
        return spike

    try:
        import numpy as np
        import pandas as pd

        ts = pd.Timestamp(target_ts)
        ts_naive = ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo else ts
        time_vals = pd.to_datetime(ds["time"].values)
        if getattr(time_vals, "tz", None) is not None:
            time_vals = time_vals.tz_convert("UTC").tz_localize(None)
        idx = int(np.argmin(np.abs(time_vals - ts_naive)))

        for var_name, attr_name in [
            ("so2", "so2"),
            ("no2", "no2"),
            ("co", "co"),
            ("pm2_5", "pm25"),
            ("pm10", "pm10"),
        ]:
            if var_name in ds.data_vars:
                arr = ds[var_name].isel(time=idx)
                val = float(np.nanmean(arr.values))
                if not np.isnan(val):
                    if isinstance(spike, dict):
                        spike[attr_name] = val
                    else:
                        setattr(spike, attr_name, val)
    except Exception:
        return spike

    return spike
