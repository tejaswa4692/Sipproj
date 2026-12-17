import glob
import math
import os
import random

import numpy as np
import pandas as pd

import config


def _load_truth_series():
    series = {}
    hf_csvs = sorted(glob.glob(os.path.join("HuggingFaceStuff", "*.csv")))
    if hf_csvs:
        df = pd.read_csv(hf_csvs[0])
        if "vehicle_air_data.baro_pressure_pa" in df:
            series["baro"] = df["vehicle_air_data.baro_pressure_pa"].ffill().bfill().to_numpy() / 100.0
        if "sensor_combined.gyro_rad[0]" in df:
            series["gyro"] = np.degrees(df["sensor_combined.gyro_rad[0]"].ffill().bfill().to_numpy())
        if "vehicle_magnetometer.magnetometer_ga[0]" in df:
            series["mag"] = df["vehicle_magnetometer.magnetometer_ga[0]"].ffill().bfill().to_numpy() * 100.0
        for col in ("airspeed_validated.indicated_airspeed_m_s", "airspeed.indicated_airspeed_m_s"):
            if col in df:
                series["air"] = df[col].ffill().bfill().to_numpy()
                break
        for col in ("vehicle_optical_flow.pixel_flow[0]", "optical_flow.pixel_flow_x_integral"):
            if col in df:
                series["flow"] = df[col].ffill().bfill().to_numpy()
                break

    archive_csv = os.path.join("archive", "01_Data_Processed.csv")
    if "gyro" not in series and os.path.exists(archive_csv):
        data = pd.read_csv(archive_csv, sep=None, engine="python")
        series["gyro"] = data.select_dtypes("float").iloc[:, :6].dropna().iloc[:, 3].to_numpy()

    return series


TRUTH_SERIES = _load_truth_series()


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
        return 30 * math.sin(t / 30)

    def ambient(self, cold):
        base = config.COLD_AMBIENT if cold else config.AMBIENT
        return base + random.gauss(0, 0.3)
