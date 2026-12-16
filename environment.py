"""Ground truth. Uses UAV flight CSV from HuggingFaceStuff/ if present; falls back to archive CSV or simulation."""
import glob
import math
import os
import random

import numpy as np
import pandas as pd

import config

TRUTH_SERIES = {}

# Prefer converted UAV flight CSVs in HuggingFaceStuff/
_hf_csvs = sorted(glob.glob(os.path.join("HuggingFaceStuff", "*.csv")))
if _hf_csvs:
    _df = pd.read_csv(_hf_csvs[0])
    if "vehicle_air_data.baro_pressure_pa" in _df:
        TRUTH_SERIES["baro"] = (_df["vehicle_air_data.baro_pressure_pa"].ffill().bfill().to_numpy() / 100.0)
    if "sensor_combined.gyro_rad[0]" in _df:
        TRUTH_SERIES["gyro"] = np.degrees(_df["sensor_combined.gyro_rad[0]"].ffill().bfill().to_numpy())
    if "vehicle_magnetometer.magnetometer_ga[0]" in _df:
        TRUTH_SERIES["mag"] = (_df["vehicle_magnetometer.magnetometer_ga[0]"].ffill().bfill().to_numpy() * 100.0)
    for _col in ("airspeed_validated.indicated_airspeed_m_s", "airspeed.indicated_airspeed_m_s"):
        if _col in _df:
            TRUTH_SERIES["air"] = _df[_col].ffill().bfill().to_numpy()
            break
    for _col in ("vehicle_optical_flow.pixel_flow[0]", "optical_flow.pixel_flow_x_integral"):
        if _col in _df:
            TRUTH_SERIES["flow"] = _df[_col].ffill().bfill().to_numpy()
            break

# Fallback for gyro from archive CSV if not loaded above
_ARCHIVE_CSV = os.path.join("archive", "01_Data_Processed.csv")
if "gyro" not in TRUTH_SERIES and os.path.exists(_ARCHIVE_CSV):
    _data = pd.read_csv(_ARCHIVE_CSV, sep=None, engine="python")
    TRUTH_SERIES["gyro"] = _data.select_dtypes("float").iloc[:, :6].dropna().iloc[:, 3].to_numpy()


class Environment:
    def __init__(self):
        self.t = 0

    def step(self):
        self.t += 1

    def truth(self, kind):
        if kind in TRUTH_SERIES and len(TRUTH_SERIES[kind]) > 0:
            series = TRUTH_SERIES[kind]
            return float(series[self.t % len(series)])
        t = self.t
        if kind == "baro":
            return 1013.25 + 1.5 * math.sin(t / 60) + 0.5 * math.sin(t / 17)
        if kind == "gyro":
            return 2.0 * math.sin(t / 12)
        if kind == "air":
            return 15 + 4 * math.sin(t / 40)
        if kind == "mag":
            return 45 + 3 * math.sin(t / 25)
        return 30 * math.sin(t / 30)          # optical flow

    def ambient(self, cold):
        base = config.COLD_AMBIENT if cold else config.AMBIENT
        return base + random.gauss(0, 0.3)
