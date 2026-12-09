# AISE 4010 Final Project (Group 3): 10-minute Solar Generation Forecasting

Forecast the next 10-minute output of one PV plant (Plant 1 of the 137 Alabama plants in
`data/solar_AL.txt.gz`, year 2006) from its previous 36 readings (6 hours). Every model is trained and
evaluated under the same protocol in one notebook, from a persistence baseline through an MLP, CNN,
SimpleRNN, LSTM, TCN and Transformer, with grid-search tuning, a single final test, failure and
reliability analysis, and deployment of the finalist on an NVIDIA Jetson Orin Nano.

**Finalist:** tuned TCN (16 filters, kernel 3, dilations 1-2-4-8, dropout 0.1, learning rate 0.0005).
It was selected on validation data before testing. Test MAE is 0.9001 vs 0.9979 for persistence (9.8%
lower). An independent full retrain chose the same configuration but gave a 4.1% gain, so we claim a
modest improvement (about 4–10% in two runs), not a precise one.

## Repository layout

| Path | Contents |
|---|---|
| `AISE4010_Project_Group03.ipynb` | The whole project: Stage 1 (data, baselines, MLP, CNN), Stage 2 (RNN, LSTM, TCN, HPO), Stage 3 (Transformer, final test, analysis, Jetson) |
| `data/solar_AL.txt.gz` | Dataset ([source](https://github.com/laiguokun/multivariate-time-series-data/tree/master/solar-energy)) |
| `checkpoints/` | Every trained model (`.keras`), the selected configurations (`stage2_finalist_config.json`, `stage3_best_transformer_config.json`) and the fitted scaler (`stage2_preprocessing.joblib`) |
| `logs/` | Per-epoch training histories, grid-search tables, training times, comparison/test results and analysis outputs |
| `jetson/` | NumPy deployment of the finalist for the Jetson, with results and a screenshot ([jetson/README.md](jetson/README.md)) |
| `requirements.txt` | Package versions used to run the committed notebook and the retraining check (the Stage 2 and 3 models were trained in a different environment) |

## Setup

Tested with Python 3.13 on Windows 11 (CPU only).

```
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Running the notebook

1. Open the notebook and run the **smoke test** (Section 0). In under a minute it checks the whole
   pipeline on a 2,000-row slice and reloads all nine saved models, confirming each reproduces the
   validation and test MAE recorded in `logs/`.
2. **Restart & Run All.** The configuration cell at the top sets `RETRAIN = False` by default: models
   load from `checkpoints/`, training curves and HPO tables load from `logs/`, and every evaluation,
   table and figure is computed live in a few minutes.
3. To retrain everything from scratch, set `RETRAIN = True` (about 50 minutes on a laptop CPU). This
   overwrites `checkpoints/` and `logs/`. Expect different Stage 2 and Stage 3 numbers: the committed
   models were trained on another computer and TensorFlow build, and fixed seeds do not make results
   identical across environments (see the retraining check below). The numbers in the notebook's text
   describe the committed models. Run `python jetson/export_tcn.py` afterwards to refresh the Jetson
   export.

Cells run strictly top to bottom. The notebook prints the package versions and the Git commit it was
run from near the top, so the outputs can be matched to a commit.

## Evaluation protocol

- Chronological split 60/20/20: train Jan 1 – Aug 7, validation Aug 8 – Oct 19, test Oct 20 – Dec 31.
- StandardScaler fitted on training data only; no imputation (the data has no missing values).
- 36-step input windows, 1-step (10-minute) horizon; validation/test windows use the last 36 steps of
  the previous split as context.
- MSE loss, Adam, batch size 32, up to 60 epochs, early stopping with patience 5 (best weights restored).
- MAE and RMSE in original dataset units. Model and hyperparameter selection use validation MAE only;
  the finalist is locked before the test evaluation. Later test-set analyses are diagnostics only and
  changed no model or setting.

## Results for the committed models (test set, 10,512 windows)

| Model | Val MAE | Test MAE | Test RMSE | Test MAE vs persistence |
|---|---|---|---|---|
| **Tuned TCN (finalist)** | 1.4600 | **0.9001** | **2.2225** | **−9.8%** |
| TCN | 1.5088 | 0.9810 | 2.2595 | −1.7% |
| Persistence | 1.6107 | 0.9979 | 2.4977 | — |
| Tuned Transformer | 1.5659 | 1.0649 | 2.4048 | +6.7% |
| Tuned CNN | 1.6485 | 1.1380 | 2.3793 | +14.0% |
| LSTM | 1.6498 | 1.1461 | 2.3286 | +14.9% |
| RNN | 1.6562 | 1.1471 | 2.3827 | +15.0% |
| CNN | 1.6962 | 1.2078 | 2.4147 | +21.0% |
| Initial Transformer | 1.8314 | 1.4099 | 2.7150 | +41.3% |
| MLP | 2.0532 | 1.5906 | 2.6189 | +59.4% |

A day-level bootstrap gives a 95% CI of −0.125 to −0.067 for the finalist's MAE difference from
persistence. It covers the choice of test days for these fixed weights, not variation between training
runs. The gain is largest during rapid changes (18% lower MAE than persistence), and sudden drops in
output are the main failure regime. See Stage 3 of the notebook for the full analysis and limitations.

### Retraining check

One full `RETRAIN = True` run (same code, data and seed, in the `requirements.txt` environment) is
recorded in `logs/retrain_check/`. It was not used to choose any model.

| Model | Test MAE (committed) | Test MAE (retrained) |
|---|---|---|
| Tuned TCN | 0.9001 (−9.8% vs persistence) | 0.9572 (−4.1%) |
| TCN | 0.9810 (−1.7%) | 1.0412 (+4.3%) |
| Tuned Transformer | 1.0649 (+6.7%) | 1.0556 (+5.8%) |
| LSTM | 1.1461 (+14.9%) | 1.2383 (+24.1%) |

The same configurations were selected and the tuned TCN ranked first both times, but the size of its
gain is not stable.

## Jetson deployment

The finalist runs on a Jetson Orin Nano with NumPy only (no TensorFlow): same validation MAE as Keras,
about 2 ms per forecast. Steps and results are in [jetson/README.md](jetson/README.md).
