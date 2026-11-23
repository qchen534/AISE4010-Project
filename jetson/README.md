# Running the tuned TCN on the Jetson Orin Nano

Same approach as Lab 6: the Jetson has no TensorFlow, so the trained TCN is
exported as plain weight arrays and run with NumPy.

| File | Where it runs | What it does |
|---|---|---|
| `export_tcn.py` | Laptop (needs TensorFlow) | Loads `checkpoints/stage2_best_tcn.keras` and writes `tcn_model.npz`: weights, scaler, the full validation set and Keras' predictions |
| `tcn_forecast.py` | Jetson (NumPy only) | Runs the TCN, checks it matches Keras, reports validation MAE/RMSE, timing, and the next forecast |

## 1. On the laptop: export the model

From the `AISE4010-Project` folder:

```
python jetson/export_tcn.py
python jetson/tcn_forecast.py   # optional: test it on the laptop first (run inside jetson/)
```

`tcn_model.npz` should print a Keras validation MAE of 1.4600.

## 2. Connect to the Jetson (Lab 6, B2)

1. Windows laptop: *Settings → Network & internet → Mobile hotspot*, name `AISE-ORINNANO-<N>`
   (from the Jetson's sticker), password from the lab, then turn the hotspot on.
2. Power on the Jetson and wait about a minute for its IP (`192.168.137.x`) to appear
   in the hotspot's device list.
3. `ssh aise4010@192.168.137.x`, then `mkdir -p group3_project`.

## 3. Copy and run

In a **new laptop terminal** (not the SSH window), from the `jetson` folder:

```
scp tcn_model.npz tcn_forecast.py aise4010@192.168.137.x:group3_project/
```

In the SSH window:

```
cd group3_project
python3 tcn_forecast.py
```

Expected: validation MAE 1.4600 and `max |NumPy - Keras|` close to 0.

For the CPU/GPU/power observation, open a second SSH window with `sudo tegrastats`,
then run `python3 tcn_forecast.py 3000` in the first window.

## 4. Shut down

`sudo shutdown -h now`, wait for the fan to stop, then unplug the Jetson and turn off the hotspot.

## Results

Jetson run on 2026-11-23: NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super,
Python 3.12.3, NumPy 1.26.4, 6 CPU cores.

| Measure | Laptop (Windows, 12 cores) | Jetson Orin Nano (6 cores) |
|---|---|---|
| Validation MAE / RMSE | 1.4600 / 3.3481 | 1.4600 / 3.3481 |
| max \|NumPy − Keras\| | 0.000008 | 0.000008 |
| Full validation set (10,512 windows) | 1.11 s (0.106 ms/window) | 2.55 s (0.242 ms/window) |
| One forecast (median of 300) | 0.48 ms | 2.06 ms |
| Next 10 min after Dec 31 23:50 | 0.02 | 0.02 |

The Jetson gives the same predictions and the same validation MAE as Keras on the laptop,
without TensorFlow. It is about 2–4× slower than the laptop, but 2 ms per forecast is far
inside the 10-minute interval between new observations.

**Idle Jetson (`sudo tegrastats`):** RAM 777 / 7,485 MB, all 6 CPU cores at 0% (729 MHz),
GPU (`GR3D_FREQ`) 0%, board input power (`VDD_IN`) about 4.4 W, temperatures about 47–49 °C.
These are coarse whole-board readings, not a per-model energy measurement.

![tcn_forecast.py and tegrastats output on the Jetson Orin Nano](jetson_run.png)
