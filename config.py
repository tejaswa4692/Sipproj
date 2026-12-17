NUM_NODES = 10
SETPOINT = 25.0
AMBIENT = 25.0
COLD_AMBIENT = 5.0
HEATER_POWER = 2.5
LEAK = 0.05
PACKET_LOSS = 0.02

WINDOW = 20
RECAL_AFTER = 30
MAX_RECALS = 3
MODEL_FILE = "model5.joblib"

# name: (title, noise, thermal_bias_per_C, aging_per_step, fault_key)
SENSORS = {
    "baro": ("BAROMETER  hPa", 0.05, 0.08, 0.02, "b"),
    "gyro": ("GYROSCOPE  deg/s", 0.04, 0.03, 0.01, "g"),
    "air": ("AIRSPEED  m/s", 0.20, 0.10, 0.06, "a"),
    "mag": ("MAGNETOMETER  µT", 0.30, 0.15, 0.10, "m"),
    "flow": ("OPTICAL FLOW  px/s", 0.50, 0.25, 0.18, "o"),
}
