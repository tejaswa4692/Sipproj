"""Collects packets, runs the ML model and decides on preventive measures."""
from collections import deque
import numpy as np

import config
import detector

KINDS = tuple(config.SENSORS)


class BaseStation:
    def __init__(self):
        self.models = detector.load()
        keys = [(n, k) for n in range(config.NUM_NODES) for k in KINDS]
        self.windows = {key: deque(maxlen=config.WINDOW) for key in keys}
        self.offset = {key: 0.0 for key in keys}
        self.flag = {key: False for key in keys}
        self.stuck = {key: 0 for key in keys}
        self.recals = {key: 0 for key in keys}
        self.faulty = set()
        self.log = deque(maxlen=8)
        self.t = 0

    @property
    def dead(self):
        return {n for n, _ in self.faulty}

    def note(self, message):
        self.log.append(f"t={self.t:4d}  {message}")

    def process(self, packets, nodes):
        self.t += 1
        for kind in KINDS:
            values = {p["node"]: p[kind] - self.offset[p["node"], kind] for p in packets}
            trusted = [v for n, v in values.items() if (n, kind) not in self.faulty]
            if not trusted:
                continue
            reference = np.median(trusted)   # robust as long as most sensors are healthy
            for n, v in values.items():
                self.windows[n, kind].append(v - reference)

        full = [k for k, w in self.windows.items() if len(w) == config.WINDOW]
        for kind in KINDS:
            keys = [k for k in full if k[1] == kind]
            if not keys:
                continue
            preds = self.models[kind].predict([detector.features(self.windows[k]) for k in keys])
            for key, pred in zip(keys, preds):
                if pred and not self.flag[key]:
                    self.note(f"Node {key[0] + 1} {kind}: drift detected")
                elif not pred and self.flag[key]:
                    self.note(f"Node {key[0] + 1} {kind}: back to normal")
                self.flag[key] = bool(pred)

        temps = {p["node"]: p["temp"] for p in packets}
        self.act(temps, nodes)

    def act(self, temps, nodes):
        for key, drifting in self.flag.items():
            n, kind = key
            if not drifting or key in self.faulty or n not in temps:
                self.stuck[key] = 0
                continue
            # 1) Cold enclosure: fix the physical cause first.
            if temps[n] < config.SETPOINT - 3:
                if not nodes[n].heater_enabled:
                    nodes[n].heater_enabled = True
                    self.note(f"Node {n + 1}: heating coil ON")
                self.stuck[key] = 0
                continue
            # 2) Temperature is fine but drift remains: heat cannot fix this.
            self.stuck[key] += 1
            if self.stuck[key] < config.RECAL_AFTER:
                continue
            self.stuck[key] = 0
            if self.recals[key] >= config.MAX_RECALS:
                self.faulty.add(key)
                nodes[n].heater_enabled = False
                for k in KINDS:
                    self.windows[n, k].clear()
                    self.flag[n, k] = False
                self.note(f"Node {n + 1} {kind}: DEAD, node removed")
                continue
            self.offset[key] += float(np.mean(self.windows[key]))
            self.windows[key].clear()
            self.flag[key] = False
            self.recals[key] += 1
            self.note(f"Node {n + 1} {kind}: software recalibration")
