import config
from sensors import Barometer, Gyroscope


class SensorNode:
    def __init__(self, node_id):
        self.id = node_id
        self.baro = Barometer()
        self.gyro = Gyroscope()
        self.temperature = config.SETPOINT
        self.cold = False
        self.heater_enabled = False   # set by the base station
        self.heating = False          # is the coil on right now

    def step(self, env):
        self.heating = self.heater_enabled and self.temperature < config.SETPOINT
        self.temperature += (env.ambient(self.cold) - self.temperature) * config.LEAK
        if self.heating:
            self.temperature += config.HEATER_POWER
        return {
            "node": self.id,
            "baro": self.baro.read(env.pressure, self.temperature),
            "gyro": self.gyro.read(env.angular_rate, self.temperature),
            "temp": self.temperature,
        }