# AISE4010-Project
AISE4010 Deep Learning Course Project

## Notebook dependencies

Use the project's virtual environment and install the dependencies in `requirements.txt`. Start Jupyter with the project directory as its working directory and select that environment's kernel. The notebook uses TensorFlow, scikit-learn, pandas, NumPy, Matplotlib, and statsmodels.

## Notebook run modes

At the top of `AISE4010_Project_Group03.ipynb`, set the options in the **Run the notebook** cell, restart the kernel, and run all cells:

| Goal | `RUN_FULL_TRAINING` | `CHECKPOINT_SET` |
| --- | --- | --- |
| Use the original saved checkpoints | `False` | `"baseline"` |
| Use a later set of checkpoints | `False` | `"branch"` |
| Train all models and searches | `True` | `"baseline"` (or `"branch"`) |

Saved mode reconstructs the data preparation and loads the saved validation comparison, then runs final evaluation and diagnostics without training. Training cells are skipped, so their historical outputs are not recreated in that run. Full training may take a long time. Both modes print their run directory and write checkpoints, logs and figures there, leaving the project's original files untouched.

The baseline snapshot is created from the project's current `checkpoints/` and `logs/` on first use, unless it already exists. On the development machine it has already been preserved. Snapshots are local under the Git-ignored `demo_runs/snapshots/` directory; copy them separately if they are needed on another machine. Their recorded file hashes are checked before use, and an existing snapshot is never overwritten automatically.

For a new branch snapshot, set `CHECKPOINT_SET = "branch"` and set `BRANCH_SNAPSHOT_SOURCE` to a **completed** run directory with matching `checkpoints/` and `logs/`, including `logs/stage3_validation_comparison.csv`. For example, after full training completes, use the run directory printed at the end. The branch snapshot is created the first time and can subsequently be loaded by setting `CHECKPOINT_SET` to `"branch"`; its source is not overwritten. Choose the matching preprocessing, validation evidence, and models from one run. Do not use test performance to select a new finalist.

Every notebook run creates a new directory under `demo_runs/`. Its `run.json` records the snapshot, mode and notebook hash, and is marked completed at the end. A run left marked running did not reach the final cell. The pre-check verifies the locked TCN is a validation winner (allowing ties) and that the loaded checkpoint reproduces the validation comparison; if another model wins, it stops for review before final test evaluation.

## Demo 3 completed training run

The committed notebook contains the outputs of a complete training run. `TRAINING_VERBOSE` in the run-options cell controls Keras fit output: 0 suppresses progress bars, 1 displays them, and 2 prints one line per epoch. Full training is time-consuming; do not restart and run all during the demo unless you intend to retrain. The concise interpretation is in `DEMO3_INTERPRETATION.txt`. The test set had already been inspected before this retraining, so the final comparison is a repeat evaluation.

The committed checkpoints and logs are from the completed run. Existing local snapshots are not automatically replaced: an older `baseline` snapshot may contain previous weights and results. For saved-mode evaluation, ensure the selected snapshot corresponds to the committed artifacts; on a fresh checkout the baseline snapshot is created from those artifacts. The Jetson export and measurements predate this run and require revalidation against the current checkpoint.
