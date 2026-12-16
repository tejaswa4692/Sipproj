# Sensor Network Simulation

Needs Python 3 and Tk (on Arch: `sudo pacman -S tk`).

First time:

```
python -m venv .venv
source .venv/bin/activate    # fish: source .venv/bin/activate.fish
pip install numpy matplotlib scikit-learn joblib pandas
```

Run:

```
python main.py
```

The first launch trains the models, so it takes a bit longer.

If `archive/01_Data_Processed.csv` is present it is used for the gyro, otherwise the gyro is simulated.

Keys (click the window first):

- `c` cold snap
- `b` `g` `a` `m` `o` age a barometer, gyro, airspeed, magnetometer or optical flow sensor
- `r` remove faults
- `space` pause