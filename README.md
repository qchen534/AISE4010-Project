# AISE 4010 Final Project (Group 3): 10-minute Solar Generation Forecasting

Forecast the next 10-minute output of one PV plant (Plant 1 of the 137 Alabama plants in
`solar_AL.txt.gz`, year 2006) from its previous 36 readings (6 hours). Every model is trained and
evaluated under the same protocol in one notebook, from a persistence baseline through an MLP, CNN,
SimpleRNN, LSTM, TCN and Transformer, with grid-search tuning, a single final test, failure and
reliability analysis, and deployment of the finalist on an NVIDIA Jetson Orin Nano.

**Finalist:** tuned TCN (16 filters, kernel 3, dilations 1-2-4-8, dropout 0.1, learning rate 0.0005).
Test MAE 0.9001 vs 0.9979 for persistence (9.8% lower), selected on validation data before the test
set was used.

## Repository layout

| Path | Contents |
|---|---|
| `AISE4010_Project_Group#3.ipynb` | The whole project: Stage 1 (data, baselines, MLP, CNN), Stage 2 (RNN, LSTM, TCN, HPO), Stage 3 (Transformer, final test, analysis, Jetson) |
| `solar_AL.txt.gz` | Dataset ([source](https://github.com/laiguokun/multivariate-time-series-data/tree/master/solar-energy)) |
| `checkpoints/` | Every trained model (`.keras`), the selected configurations (`stage2_finalist_config.json`, `stage3_best_transformer_config.json`) and the fitted scaler (`stage2_preprocessing.joblib`) |
| `logs/` | Per-epoch training histories, grid-search tables, training times, comparison/test results and analysis outputs |
| `jetson/` | NumPy deployment of the finalist for the Jetson, with results and a screenshot ([jetson/README.md](jetson/README.md)) |
| `requirements.txt` | Package versions used to produce the committed outputs |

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
3. To retrain everything from scratch, set `RETRAIN = True` (about 40 minutes on a laptop CPU). This
   overwrites `checkpoints/` and `logs/`; results can differ slightly between machines and TensorFlow
   versions even with fixed seeds and deterministic ops.

Cells run strictly top to bottom. The notebook prints the package versions and the Git commit it was
run from near the top, so the outputs can be matched to a commit.

## Evaluation protocol

- Chronological split 60/20/20: train Jan 1 – Aug 7, validation Aug 8 – Oct 19, test Oct 20 – Dec 31.
- StandardScaler fitted on training data only; no imputation (the data has no missing values).
- 36-step input windows, 1-step (10-minute) horizon; validation/test windows use the last 36 steps of
  the previous split as context.
- MSE loss, Adam, batch size 32, up to 60 epochs, early stopping with patience 5 (best weights restored).
- MAE and RMSE in original dataset units. Model and hyperparameter selection use validation MAE only;
  the test set is evaluated once, after the finalist is locked.

## Results (test set, 10,512 windows)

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
persistence. The gain is concentrated in rapid ramps (18% lower MAE than persistence); the main failure
regime is sudden cloud drops. See Stage 3 of the notebook for the full analysis and limitations.

## Jetson deployment

The finalist runs on a Jetson Orin Nano with NumPy only (no TensorFlow): same validation MAE as Keras,
about 2 ms per forecast. Steps and results are in [jetson/README.md](jetson/README.md).
