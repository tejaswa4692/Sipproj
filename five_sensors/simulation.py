"""Wires environment -> nodes -> network -> base station and keeps history."""
from collections import deque
import random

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

    def step(self):
        self.env.step()
        packets = transmit([node.step(self.env) for node in self.nodes if node.id not in self.base.dead])
        self.base.process(packets, self.nodes)
        received = {p["node"]: p for p in packets}
        for kind, series in self.history.items():
            for i, line in enumerate(series):
                line.append(received[i][kind] if i in received else float("nan"))

    def inject(self, fault):
        node = random.choice([n for n in self.nodes if n.id not in self.base.dead] or self.nodes)
        if fault == "cold":
            node.cold = True
        else:
            node.sensors[fault].aging = True
        self.base.note(f">> injected {fault} fault on node {node.id + 1}")

    def clear_faults(self):
        for node in self.nodes:
            node.cold = False
            for sensor in node.sensors.values():
                sensor.aging = False
        self.base.note(">> fault sources removed")
