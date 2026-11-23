"""Run the tuned Stage 2 TCN with NumPy only - TensorFlow is not needed.

Usage:  python3 tcn_forecast.py          check, time and forecast with the TCN
        python3 tcn_forecast.py 3000     time 3000 forecasts (watch it with: sudo tegrastats)

Needs tcn_model.npz (made by export_tcn.py) in the same folder.
"""
import json
import os
import platform
import sys
import time

import numpy as np


def causal_conv(x, W, b, dilation):
    """Causal dilated Conv1D: step t only sees steps t, t-d, t-2d, ...

    x: (samples, steps, channels_in), W: (kernel, channels_in, channels_out)
    """
    kernel = W.shape[0]
    pad = (kernel - 1) * dilation
    x = np.pad(x, ((0, 0), (pad, 0), (0, 0)))      # zeros before the window
    steps = x.shape[1] - pad
    out = b + sum(
        x[:, j * dilation:j * dilation + steps] @ W[j]
        for j in range(kernel)
    )
    return out


def layer_norm(x, gamma, beta, eps):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def relu(x):
    return np.maximum(x, 0.0)


def predict(w, meta, X):
    """Forward pass of the TCN (dropout does nothing after training)."""
    x = X
    for block, dilation in enumerate(meta["dilations"]):
        # Block 1 has 1 input channel, so its shortcut is a 1x1 convolution
        shortcut = (
            x @ w["shortcut_W"][0] + w["shortcut_b"] if block == 0 else x
        )
        for k in (2 * block, 2 * block + 1):
            x = causal_conv(x, w[f"conv{k}_W"], w[f"conv{k}_b"], dilation)
            x = layer_norm(x, w[f"norm{k}_gamma"], w[f"norm{k}_beta"],
                           meta["epsilon"])
            x = relu(x)
        x = relu(shortcut + x)

    # Dense layer on the newest time step
    z = x[:, -1] @ w["dense_W"] + w["dense_b"]
    return z[:, 0] * meta["std"] + meta["mean"]


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 300

    data = np.load("tcn_model.npz")
    meta = json.loads(str(data["meta"]))
    w = {k: data[k] for k in data.files}

    board = "/proc/device-tree/model"              # only exists on boards such as the Jetson
    device = (open(board).read().strip("\x00\n ")
              if os.path.exists(board) else platform.machine())
    print("%s | %s | Python %s | NumPy %s | %d CPU cores\n" % (
        platform.node(), device, platform.python_version(),
        np.__version__, os.cpu_count()))

    # Full validation set: same answers as Keras, same accuracy as the notebook?
    start = time.perf_counter()
    pred = predict(w, meta, w["val_X"])
    batch_s = time.perf_counter() - start

    diff = np.abs(pred - w["keras_pred"]).max()
    mae = np.abs(pred - w["val_y"]).mean()
    rmse = np.sqrt(np.mean((pred - w["val_y"]) ** 2))

    # One forecast at a time, as in real use
    one = w["val_X"][:1]
    for _ in range(10):
        predict(w, meta, one)                      # warm-up
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        predict(w, meta, one)
        times.append(time.perf_counter() - start)

    next_value = predict(w, meta, w["last_X"])[0]

    print("model:                     %s (%s parameters)" % (
        meta["model"], format(meta["params"], ",")))
    print("validation windows:        %d" % len(pred))
    print("validation MAE / RMSE:     %.4f / %.4f  (notebook MAE: %.4f)" % (
        mae, rmse, meta["notebook_val_mae"]))
    print("max |NumPy - Keras|:       %.6f" % diff)
    print("full validation set:       %.3f s (%.4f ms per window)" % (
        batch_s, 1000 * batch_s / len(pred)))
    print("one forecast (median):     %.3f ms over %d runs" % (
        1000 * np.median(times), runs))
    print("next 10 min after Dec 31 23:50: %.2f (dataset units)" % next_value)


if __name__ == "__main__":
    main()
