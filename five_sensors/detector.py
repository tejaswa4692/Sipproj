"""ML drift detector: one Random Forest per sensor type."""
import os
import random
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import config

NOISE = {k: v[1] for k, v in config.SENSORS.items()}


def features(window):
    """window = recent residuals (node reading minus network median)."""
    y = np.asarray(window)
    slope = np.polyfit(np.arange(len(y)), y, 1)[0]
    return [y.mean(), abs(y.mean()), y.std(), slope]


def make_dataset(noise, n=6000):
    """Synthetic windows: healthy, offset drift and ramp drift."""
    X, labels = [], []
    for _ in range(n):
        kind = random.choice(["healthy", "healthy", "offset", "ramp"])
        offset = random.gauss(0, noise * 0.5)
        slope = 0.0
        if kind == "offset":
            offset = random.choice([-1, 1]) * random.uniform(noise * 4, noise * 40)
        elif kind == "ramp":
            offset = random.choice([-1, 1]) * random.uniform(noise * 3, noise * 20)
            slope = np.sign(offset) * random.uniform(0, noise * 0.5)
        window = [offset + slope * i + random.gauss(0, noise) for i in range(config.WINDOW)]
        X.append(features(window))
        labels.append(int(kind != "healthy"))
    return X, labels


def train():
    models = {}
    for name, noise in NOISE.items():
        X, y = make_dataset(noise)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25)
        model = RandomForestClassifier(n_estimators=40, max_depth=8).fit(Xtr, ytr)
        print(f"{name}: test accuracy on synthetic data = {model.score(Xte, yte):.3f}")
        models[name] = model
    joblib.dump(models, config.MODEL_FILE)
    return models


def load():
    return joblib.load(config.MODEL_FILE) if os.path.exists(config.MODEL_FILE) else train()


if __name__ == "__main__":
    train()
