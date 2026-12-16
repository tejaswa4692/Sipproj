"""Ground truth. Gyro comes from the CSV if present; everything else is simulated."""
import math
import os
import random
import config

GYRO = None
CSV = "archive/01_Data_Processed.csv"
if os.path.exists(CSV):
    import pandas as pd
    data = pd.read_csv(CSV, sep=None, engine="python")
    GYRO = data.select_dtypes("float").iloc[:, :6].dropna().iloc[:, 3].to_numpy()


class Environment:
    def __init__(self):
        self.t = 0

    def step(self):
        self.t += 1

    def truth(self, kind):
        t = self.t
        if kind == "baro":
            return 1013.25 + 1.5 * math.sin(t / 60) + 0.5 * math.sin(t / 17)
        if kind == "gyro":
            return GYRO[t % len(GYRO)] if GYRO is not None else 2.0 * math.sin(t / 12)
        if kind == "air":
            return 15 + 4 * math.sin(t / 40)
        if kind == "mag":
            return 45 + 3 * math.sin(t / 25)
        return 30 * math.sin(t / 30)          # optical flow

    def ambient(self, cold):
        base = config.COLD_AMBIENT if cold else config.AMBIENT
        return base + random.gauss(0, 0.3)
