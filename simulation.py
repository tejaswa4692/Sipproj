"""Wires environment -> nodes -> network -> base station and keeps history."""
from collections import deque
import math
import random

import numpy as np

import config
from environment import Environment
from node import SensorNode
from network import transmit
from base_station import BaseStation


class Simulation:
    def __init__(self):
        self.env = Environment()
        self.nodes = [SensorNode(i) for i in range(config.NUM_NODES)]
        self.base = BaseStation()
        self.history = {k: [deque(maxlen=200) for _ in self.nodes] for k in (*config.SENSORS, "temp")}
        self.median_history = {k: deque(maxlen=200) for k in (*config.SENSORS, "temp")}
        self.residual_history = {k: deque(maxlen=200) for k in config.SENSORS}
        self.timeline = {
            "t": deque(maxlen=200),
            "drifting": deque(maxlen=200),
            "heating": deque(maxlen=200),
            "dead": deque(maxlen=200),
            "recals": deque(maxlen=200),
            "pdr": deque(maxlen=200),
        }
        # Full-session records for the post-session report.
        keys = [(n, k) for n in range(config.NUM_NODES) for k in config.SENSORS]
        self.session = {
            "t": [],
            "packets_sent": 0,
            "packets_recv": 0,
            "thermal_bias": {key: [] for key in keys},
            "aging_bias": {key: [] for key in keys},
            "residual_sigma": {key: [] for key in keys},
            "flagged": {key: [] for key in keys},
            "heating_steps": {n: 0 for n in range(config.NUM_NODES)},
            "cold_steps": {n: 0 for n in range(config.NUM_NODES)},
            "events": [],  # (t, category, label)
            "prev_flags": {key: False for key in keys},
            "prev_recals": {key: 0 for key in keys},
            "prev_dead": set(),
            "prev_heating": {n: False for n in range(config.NUM_NODES)},
        }

    def step(self):
        self.env.step()
        alive_nodes = [node for node in self.nodes if node.id not in self.base.dead]
        raw_packets = [node.step(self.env) for node in alive_nodes]
        packets = transmit(raw_packets)
        self.base.process(packets, self.nodes)

        self.session["packets_sent"] += len(raw_packets)
        self.session["packets_recv"] += len(packets)

        received = {p["node"]: p for p in packets}
        for kind, series in self.history.items():
            for i, line in enumerate(series):
                line.append(received[i][kind] if i in received else float("nan"))
            vals = [
                received[i][kind]
                for i in received
                if kind == "temp" or (i, kind) not in self.base.faulty
            ]
            self.median_history[kind].append(float(np.median(vals)) if vals else float("nan"))

        t = self.env.t
        self.session["t"].append(t)
        self.timeline["t"].append(t)
        self.timeline["drifting"].append(sum(self.base.flag.values()))
        self.timeline["heating"].append(sum(1 for n in alive_nodes if n.heater_enabled))
        self.timeline["dead"].append(len(self.base.dead))
        self.timeline["recals"].append(sum(self.base.recals.values()))
        pdr = (100.0 * len(packets) / len(raw_packets)) if raw_packets else 0.0
        self.timeline["pdr"].append(pdr)

        self._record_session_step(t)

    def _record_session_step(self, t):
        s = self.session
        for kind, (_, noise, _, _, _) in config.SENSORS.items():
            max_z = 0.0
            for n, node in enumerate(self.nodes):
                key = (n, kind)
                sensor = node.sensors[kind]
                if n in self.base.dead:
                    s["thermal_bias"][key].append(float("nan"))
                    s["aging_bias"][key].append(float("nan"))
                    s["residual_sigma"][key].append(float("nan"))
                    s["flagged"][key].append(False)
                    continue

                thermal = sensor.tempco * (node.temperature - config.SETPOINT)
                aging = sensor.aging_bias
                s["thermal_bias"][key].append(thermal)
                s["aging_bias"][key].append(aging)

                win = self.base.windows[key]
                res_z = abs(win[-1]) / noise if win else 0.0
                s["residual_sigma"][key].append(res_z)
                if res_z > max_z and not math.isnan(res_z):
                    max_z = res_z

                flagged = bool(self.base.flag[key])
                s["flagged"][key].append(flagged)
                if flagged and not s["prev_flags"][key]:
                    s["events"].append((t, "drift", f"N{n + 1} {kind}"))
                s["prev_flags"][key] = flagged

                recals = self.base.recals[key]
                if recals > s["prev_recals"][key]:
                    s["events"].append((t, "recal", f"N{n + 1} {kind} R{recals}"))
                    s["prev_recals"][key] = recals

            self.residual_history[kind].append(max_z)

        for n, node in enumerate(self.nodes):
            if n not in self.base.dead:
                if node.heating:
                    s["heating_steps"][n] += 1
                if node.cold:
                    s["cold_steps"][n] += 1
                if node.heater_enabled and not s["prev_heating"][n]:
                    s["events"].append((t, "heat", f"N{n + 1} heat"))
                s["prev_heating"][n] = node.heater_enabled
            if n in self.base.dead and n not in s["prev_dead"]:
                s["events"].append((t, "dead", f"N{n + 1} dead"))
                s["prev_dead"].add(n)

    def inject(self, fault):
        node = random.choice([n for n in self.nodes if n.id not in self.base.dead] or self.nodes)
        if fault == "cold":
            node.cold = True
        else:
            node.sensors[fault].aging = True
        self.session["events"].append((self.env.t, "inject", f"N{node.id + 1} {fault}"))
        self.base.note(f">> injected {fault} fault on node {node.id + 1}")

    def clear_faults(self):
        for node in self.nodes:
            node.cold = False
            for sensor in node.sensors.values():
                sensor.aging = False
        self.session["events"].append((self.env.t, "clear", "faults cleared"))
        self.base.note(">> fault sources removed")
