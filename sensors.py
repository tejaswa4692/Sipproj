import random
import config


class Sensor:
    noise = tempco = aging_rate = 0.0

    def __init__(self):
        self.aging = False
        self.aging_bias = 0.0

    def read(self, truth, temperature):
        if self.aging:
            self.aging_bias += self.aging_rate
        thermal = self.tempco * (temperature - config.SETPOINT)
        return truth + thermal + self.aging_bias + random.gauss(0, self.noise)


class Barometer(Sensor):
    noise, tempco, aging_rate = config.BARO_NOISE, config.BARO_TEMPCO, config.BARO_AGING


class Gyroscope(Sensor):
    noise, tempco, aging_rate = config.GYRO_NOISE, config.GYRO_TEMPCO, config.GYRO_AGING