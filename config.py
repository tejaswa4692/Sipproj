NUM_NODES = 10
SETPOINT = 25.0          # sensor calibration temperature (°C)
AMBIENT = 25.0
COLD_AMBIENT = 5.0
HEATER_POWER = 2.5       # °C added per step while heating
LEAK = 0.05              # enclosure heat leak rate

BARO_NOISE = 0.05        # hPa
GYRO_NOISE = 0.04        # deg/s
BARO_TEMPCO = 0.08       # bias per °C away from setpoint
GYRO_TEMPCO = 0.03
BARO_AGING = 0.02        # bias added per step when aging
GYRO_AGING = 0.01
PACKET_LOSS = 0.02

WINDOW = 20              # samples used by the ML model
RECAL_AFTER = 30         # flagged steps before recalibration
MAX_RECALS = 3           # then the sensor is FAULTY
MODEL_FILE = "model.joblib"