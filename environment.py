import math
import random
import config


class Environment:
    def __init__(self):
        self.t = 0

    def step(self):
        self.t += 1

    @property
    def pressure(self):
        return 1013.25 + 1.5 * math.sin(self.t / 60) + 0.5 * math.sin(self.t / 17)

    @property
    def angular_rate(self):
        return 2.0 * math.sin(self.t / 12)

    def ambient(self, cold):
        base = config.COLD_AMBIENT if cold else config.AMBIENT
        return base + random.gauss(0, 0.3)