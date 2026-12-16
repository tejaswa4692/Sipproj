"""A sensor node: two sensors inside a heated enclosure."""
import config
from sensors import Sensor


class SensorNode:
    def __init__(self, node_id):
        self.id = node_id
        self.sensors = {k: Sensor(k) for k in config.SENSORS}
        self.temperature = config.SETPOINT
        self.cold = False
        self.heater_enabled = False   # commanded by the base station
        self.heating = False          # is the coil actually on right now

    def step(self, env):
        # The local thermostat stops the coil from overheating the box.
        self.heating = self.heater_enabled and self.temperature < config.SETPOINT
        self.temperature += (env.ambient(self.cold) - self.temperature) * config.LEAK
        if self.heating:
            self.temperature += config.HEATER_POWER
        packet = {"node": self.id, "temp": self.temperature}
        for kind, sensor in self.sensors.items():
            packet[kind] = sensor.read(env.truth(kind), self.temperature)
        return packet
