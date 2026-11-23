"""Export the tuned Stage 2 TCN for the Jetson (run on the laptop, needs TensorFlow).

Writes jetson/tcn_model.npz with the TCN weights, the scaler, the full validation
set and the Keras predictions, so tcn_forecast.py can run and check the model on
the Jetson with NumPy only (same approach as Lab 6).

Usage (from the AISE4010-Project folder):  python jetson/export_tcn.py
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "checkpoints" / "stage2_best_tcn.keras"
CONFIG_FILE = ROOT / "checkpoints" / "stage2_finalist_config.json"
PREPROCESSING_FILE = ROOT / "checkpoints" / "stage2_preprocessing.joblib"
DATA_FILE = ROOT / "solar_AL.txt.gz"
EXPORT_FILE = Path(__file__).resolve().parent / "tcn_model.npz"

config = json.loads(CONFIG_FILE.read_text())
scaler = joblib.load(PREPROCESSING_FILE)["scaler"]
model = tf.keras.models.load_model(MODEL_FILE)
lookback = config["lookback"]

# Rebuild the validation windows exactly as in the notebook (Sections 4-6)
series = pd.read_csv(DATA_FILE, compression="gzip", header=None)[[0]].to_numpy()
train_end = int(len(series) * 0.60)
val_end = int(len(series) * 0.80)

train = scaler.transform(series[:train_end])
val = scaler.transform(series[train_end:val_end])
val = np.concatenate([train[-lookback:], val])

X_val = np.array(
    [val[i - lookback:i] for i in range(lookback, len(val))],
    dtype=np.float32
)
y_val = scaler.inverse_transform(val[lookback:]).ravel()

# Most recent window in the dataset -> forecast the next 10 minutes
last_X = scaler.transform(series[-lookback:])[np.newaxis].astype(np.float32)

# Collect weights in the order the NumPy forward pass uses them
convs = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv1D)]
block_convs = [l for l in convs if l.kernel_size[0] > 1]
shortcuts = [l for l in convs if l.kernel_size[0] == 1]
norms = [l for l in model.layers
         if isinstance(l, tf.keras.layers.LayerNormalization)]
dense = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]

dilations = config["dilations"]
assert len(block_convs) == len(norms) == 2 * len(dilations)
assert len(shortcuts) == 1 and len(dense) == 1

arrays = {}
for k, (conv, norm) in enumerate(zip(block_convs, norms)):
    assert conv.dilation_rate[0] == dilations[k // 2]
    assert conv.padding == "causal"
    arrays[f"conv{k}_W"], arrays[f"conv{k}_b"] = conv.get_weights()
    arrays[f"norm{k}_gamma"], arrays[f"norm{k}_beta"] = norm.get_weights()

arrays["shortcut_W"], arrays["shortcut_b"] = shortcuts[0].get_weights()
arrays["dense_W"], arrays["dense_b"] = dense[0].get_weights()

mean, std = float(scaler.mean_[0]), float(scaler.scale_[0])
keras_pred = model.predict(X_val, batch_size=512, verbose=0).ravel() * std + mean

arrays.update(
    val_X=X_val,
    val_y=y_val.astype(np.float32),
    keras_pred=keras_pred.astype(np.float32),
    last_X=last_X,
    meta=np.array(json.dumps({
        "model": "Tuned TCN",
        "filters": config["filters"],
        "kernel_size": config["kernel_size"],
        "dilations": dilations,
        "lookback": lookback,
        "epsilon": float(norms[0].epsilon),
        "mean": mean,
        "std": std,
        "params": int(model.count_params()),
        "notebook_val_mae": config["validation_mae"],
    }))
)

np.savez(EXPORT_FILE, **arrays)

keras_mae = np.mean(np.abs(keras_pred - y_val))
print(f"Keras validation MAE: {keras_mae:.4f} "
      f"(notebook: {config['validation_mae']:.4f})")
print(f"Saved {EXPORT_FILE.name} "
      f"({EXPORT_FILE.stat().st_size / 1024:.0f} KB)")
