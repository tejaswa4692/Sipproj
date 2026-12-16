"""One generic sensor: truth + thermal bias + aging bias + noise."""
import random
import config


class Sensor:
    def __init__(self, kind):
        _, self.noise, self.tempco, self.aging_rate, _ = config.SENSORS[kind]
        self.aging = False
        self.aging_bias = 0.0

    def read(self, truth, temperature):
        if self.aging:
            self.aging_bias += self.aging_rate
        thermal = self.tempco * (temperature - config.SETPOINT)
        return truth + thermal + self.aging_bias + random.gauss(0, self.noise)
