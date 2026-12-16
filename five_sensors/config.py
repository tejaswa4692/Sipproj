"""All tunable numbers in one place."""
NUM_NODES = 10
SETPOINT = 25.0          # calibration temperature of the sensors (°C)
AMBIENT = 25.0
COLD_AMBIENT = 5.0
HEATER_POWER = 2.5       # °C added per step while the coil is on
LEAK = 0.05              # heat leak rate of the enclosure

BARO_NOISE = 0.05        # hPa
GYRO_NOISE = 0.04        # deg/s
BARO_TEMPCO = 0.08       # hPa of bias per °C away from setpoint
GYRO_TEMPCO = 0.03       # deg/s of bias per °C away from setpoint
BARO_AGING = 0.02        # hPa per step when an aging fault is active
GYRO_AGING = 0.01
PACKET_LOSS = 0.02

WINDOW = 20              # samples used by the ML model
RECAL_AFTER = 30         # flagged steps at good temperature before software recalibration
MAX_RECALS = 3           # after this the sensor is declared FAULTY
MODEL_FILE = "model.joblib"

# name: (title, noise, thermal bias per °C, aging bias per step, key to inject a fault)
SENSORS = {
    "baro": ("BAROMETER  hPa", 0.05, 0.08, 0.02, "b"),
    "gyro": ("GYROSCOPE  deg/s", 0.04, 0.03, 0.01, "g"),
    "air": ("AIRSPEED  m/s", 0.20, 0.10, 0.06, "a"),
    "mag": ("MAGNETOMETER  µT", 0.30, 0.15, 0.10, "m"),
    "flow": ("OPTICAL FLOW  px/s", 0.50, 0.25, 0.18, "o"),
}
MODEL_FILE = "model5.joblib"
