"""Download PX4 .ulg logs from Hugging Face (UAV-SEAD) and convert them to CSV in this folder.

Install dependencies first:
    pip install huggingface_hub pyulog pandas numpy

Usage:
    python HuggingFaceStuff/stuff.py              # download & convert 1 flight log
    python HuggingFaceStuff/stuff.py --limit 5    # download & convert 5 flight logs
    python HuggingFaceStuff/stuff.py --all        # download & convert all logs
    python HuggingFaceStuff/stuff.py --rate 20    # resample to 20 Hz (default: 10 Hz)
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ID = "aykutkabaoglu/uav-flight-anomaly-dataset"
HERE = Path(__file__).resolve().parent
ULG_DIR = HERE / "ulg"

# PX4 ULog topics -> candidate field names we care about for sensor telemetry.
TOPICS = {
    "sensor_combined": [
        "gyro_rad[0]", "gyro_rad[1]", "gyro_rad[2]",
        "accelerometer_m_s2[0]", "accelerometer_m_s2[1]", "accelerometer_m_s2[2]",
    ],
    "vehicle_air_data": ["baro_pressure_pa", "baro_alt_meter", "baro_temp_celcius"],
    "vehicle_magnetometer": ["magnetometer_ga[0]", "magnetometer_ga[1]", "magnetometer_ga[2]"],
    "airspeed_validated": ["indicated_airspeed_m_s", "true_airspeed_m_s"],
    "airspeed": ["indicated_airspeed_m_s", "true_airspeed_m_s"],
    "vehicle_optical_flow": ["pixel_flow[0]", "pixel_flow[1]"],
    "optical_flow": ["pixel_flow_x_integral", "pixel_flow_y_integral"],
    "sensor_baro": ["pressure", "temperature"],
    "sensor_gyro": ["x", "y", "z"],
    "sensor_mag": ["x", "y", "z"],
}


def require_packages():
    missing = []
    for pkg in ("huggingface_hub", "pyulog"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Missing required packages: {', '.join(missing)}")
        print("Install them in your venv with:")
        print(f"    pip install {' '.join(missing)}")
        sys.exit(1)


def list_remote_ulgs(api):
    files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")
    return sorted(f for f in files if f.lower().endswith(".ulg"))


def ulog_to_csv(ulg_path: Path, csv_path: Path, rate_hz: float) -> pd.DataFrame:
    from pyulog import ULog

    ulog = ULog(str(ulg_path))
    topic_frames = {}

    # Pick first instance (multi_id == 0) of each matching topic.
    for d in ulog.data_list:
        if d.name not in TOPICS or d.name in topic_frames:
            continue
        df = pd.DataFrame(d.data)
        if "timestamp" not in df.columns or df.empty:
            continue
        cols = [c for c in TOPICS[d.name] if c in df.columns]
        if not cols:
            cols = [c for c in df.columns if c != "timestamp" and np.issubdtype(df[c].dtype, np.number)]
        if not cols:
            continue
        sub = df[["timestamp", *cols]].copy()
        sub["timestamp"] = sub["timestamp"].astype(np.int64)
        sub = sub.rename(columns={c: f"{d.name}.{c}" for c in cols})
        sub = sub.sort_values("timestamp").drop_duplicates("timestamp")
        topic_frames[d.name] = sub

    if not topic_frames:
        available = sorted({d.name for d in ulog.data_list})
        raise RuntimeError(f"No matching sensor topics in {ulg_path.name}. Available: {available[:15]}")

    # Build uniform time grid (seconds) covering the overlapping flight window.
    t_min = min(df["timestamp"].iloc[0] for df in topic_frames.values())
    t_max = max(df["timestamp"].iloc[-1] for df in topic_frames.values())
    step_us = int(round(1_000_000 / rate_hz))
    grid = pd.DataFrame({"timestamp": np.arange(t_min, t_max + 1, step_us, dtype=np.int64)})

    merged = grid.copy()
    for name, df in topic_frames.items():
        merged = pd.merge_asof(
            merged, df, on="timestamp", direction="nearest", tolerance=step_us * 5
        )

    merged.insert(1, "time_s", (merged["timestamp"] - t_min) * 1e-6)
    merged.to_csv(csv_path, index=False)
    return merged


def main():
    parser = argparse.ArgumentParser(description="Download & convert UAV-SEAD .ulg logs to CSV.")
    parser.add_argument("--limit", type=int, default=1, help="Number of .ulg files to download (default: 1)")
    parser.add_argument("--all", action="store_true", help="Download and convert all .ulg files in the repo")
    parser.add_argument("--file", type=str, default=None, help="Specific repo path of a .ulg file to download")
    parser.add_argument("--rate", type=float, default=10.0, help="Resampling rate in Hz (default: 10.0)")
    args = parser.parse_args()

    require_packages()
    from huggingface_hub import HfApi, hf_hub_download

    ULG_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    if args.file:
        targets = [args.file]
    else:
        print(f"Listing .ulg files in {REPO_ID}...")
        all_ulgs = list_remote_ulgs(api)
        if not all_ulgs:
            print("No .ulg files found in repository.")
            sys.exit(1)
        targets = all_ulgs if args.all else all_ulgs[: max(1, args.limit)]
        print(f"Found {len(all_ulgs)} .ulg files; processing {len(targets)}.")

    for remote_path in targets:
        print(f"\nDownloading {remote_path}...")
        local_ulg = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=remote_path,
                repo_type="dataset",
                local_dir=str(ULG_DIR),
            )
        )
        safe_name = remote_path.replace("/", "_").rsplit(".", 1)[0] + ".csv"
        csv_path = HERE / safe_name
        df = ulog_to_csv(local_ulg, csv_path, rate_hz=args.rate)
        print(f"Saved {csv_path} ({len(df)} rows, {len(df.columns)} cols)")
        print("Columns:", ", ".join(df.columns))


if __name__ == "__main__":
    main()
