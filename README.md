# Drone Swarm Surveillance — Sensor Drift Detection & Mitigation

Long-duration drone swarm surveillance missions suffer from gradual **sensor drift** (thermal shifts at altitude/cold snaps and hardware aging over extended operation). Left uncorrected, drifting onboard sensors can cause bad state estimation, mid-flight faults, and cascading failures across large swarms.

This project simulates a 10-drone surveillance swarm and detects/mitigates sensor drift in real time before faults compromise the mission.

## How It Works

1. **Swarm Telemetry:** Each drone carries 5 sensors (`Barometer`, `Gyroscope`, `Airspeed`, `Magnetometer`, `Optical Flow`) inside a heated enclosure and streams readings over a lossy wireless link to the base station.
2. **ML Drift Detection:** The base station computes each drone's residual from the swarm median and runs a per-sensor **Random Forest** classifier over a 20-sample sliding window.
3. **Automated Mitigation:**
   - **Cold enclosure:** Enables the drone's heating coil first to fix thermal bias at the source.
   - **Persistent drift at normal temperature:** Applies software recalibration (offset compensation).
   - **Unrecoverable hardware:** After 3 recalibrations, marks the sensor dead and removes the drone from the active swarm to prevent corrupting swarm consensus.
4. **Live Dashboard & Post-Session Report:** Displays live sensor traces, normalized residuals, fault/mitigation timelines, a channel status matrix, and swarm topology. Closing the window (or pressing `Esc`) opens a Matplotlib **Session Drift Report** summarizing how much each sensor drifted and by what mechanism (thermal vs. aging).

## Setup

Needs Python 3 and Tk (on Arch: `sudo pacman -S tk`).

```bash
python -m venv .venv
source .venv/bin/activate    # fish: source .venv/bin/activate.fish
pip install numpy matplotlib scikit-learn joblib pandas
```

Run the simulation:

```bash
python main.py
```

The first launch trains the Random Forest models (`model5.joblib`), so it takes a few seconds longer.

## Real UAV Flight Data

- If any converted CSV is present in `HuggingFaceStuff/` (e.g., from `aykutkabaoglu/uav-flight-anomaly-dataset`), `environment.py` uses those real PX4 flight signals (`baro`, `gyro`, `mag`, and `air`/`flow` if logged) as ground truth.
- To download and convert `.ulg` logs from Hugging Face:
  ```bash
  pip install huggingface_hub pyulog
  python HuggingFaceStuff/stuff.py
  ```
- Otherwise, `archive/01_Data_Processed.csv` is used for the gyroscope and the remaining channels are simulated.

## Controls

Click the dashboard window first:

- `c` — inject a cold snap (thermal drift) on a random drone
- `b` `g` `a` `m` `o` — inject aging drift on barometer, gyro, airspeed, magnetometer, or optical flow
- `r` — clear active fault sources (does not revive removed drones)
- `space` — pause / resume
- `esc` — close dashboard and open the post-session drift report
