from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
EPISODES = {
    "EP01_Shivajinagar": BASE / "data/benchmarks/ep01_shivajinagar_2025-12-10.csv",
    "EP04_Hadapsar": BASE / "data/benchmarks/ep04_hadapsar_2026-10-25.csv",
}

POLLUTANTS = [
    "PM2.5 (µg/m³)",
    "PM10 (µg/m³)",
    "NO2 (µg/m³)",
    "SO2 (µg/m³)",
]

results = []

for episode, path in EPISODES.items():
    df = pd.read_csv(path)

    for pollutant in POLLUTANTS:
        values = pd.to_numeric(df[pollutant], errors="coerce")
        valid = values.dropna()

        if valid.empty:
            results.append({
                "episode": episode,
                "pollutant": pollutant,
                "records": len(df),
                "valid_records": 0,
                "missing_records": len(df),
                "mean": None,
                "maximum": None,
                "peak_timestamp": None,
            })
            continue

        peak_index = valid.idxmax()

        results.append({
            "episode": episode,
            "pollutant": pollutant,
            "records": len(df),
            "valid_records": len(valid),
            "missing_records": int(values.isna().sum()),
            "mean": round(float(valid.mean()), 2),
            "maximum": round(float(valid.max()), 2),
            "peak_timestamp": str(df.loc[peak_index, "Timestamp"]),
        })

output = BASE / "data/benchmarks/air_quality_episode_summary.csv"
pd.DataFrame(results).to_csv(output, index=False)

print("Saved:", output)
print(pd.DataFrame(results).to_string(index=False))
