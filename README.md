# Sleep Stage Classification

End-to-end notebook pipeline for sleep stage classification from 16 Hz wearable signals.

This project uses subject-aware validation with `GroupKFold`, engineers time-domain and FFT-based window features, compares `LightGBM` and `XGBoost`, and exports a competition-ready `submission.csv`.

## Highlights

- Single notebook workflow: `sleep_stage_classification_pipeline.ipynb`
- Trains on continuous subject recordings and converts them into 30-second windows
- Uses `GroupKFold` by subject to reduce leakage and overfitting
- Compares both `LightGBM` and `XGBoost`
- Supports GPU usage when `XGBoost` detects CUDA successfully
- Caches engineered features locally to speed up reruns

## Repository Contents

- `sleep_stage_classification_pipeline.ipynb`: main end-to-end pipeline
- `requirements.txt`: Python dependencies for local setup
- `.gitignore`: excludes datasets, caches, and generated outputs from version control

## Dataset

The dataset is intentionally **not included** in this repository.

To run the notebook, place the competition files in the project root with the following layout:

```text
Sleep Stage Classification/
|-- train/
|   `-- train/
|       |-- train001.csv
|       |-- train002.csv
|       `-- ...
|-- test_segment/
|   `-- test_segment/
|       |-- test001/
|       |   |-- test001_00000.csv
|       |   |-- test001_00001.csv
|       |   `-- ...
|       |-- test002/
|       `-- ...
`-- sample_submission.csv
```

## Method

1. Load raw train CSV files for each subject.
2. Segment train data into 30-second windows at 16 Hz (`480` rows per window).
3. Build statistical and spectral features per window:
   - mean, std, min, max, median, quantiles
   - peak-to-peak range, RMS, absolute mean
   - first-difference statistics
   - zero-crossing rate
   - FFT total power, dominant frequency, spectral entropy
   - band-power summaries
4. Use `GroupKFold` with subject IDs as groups.
5. Train and evaluate `LightGBM` and `XGBoost` with weighted F1-score.
6. Select the best model and generate `submission.csv`.

## Features Used

The notebook extracts features from these channels:

- `BVP`
- `ACC_X`
- `ACC_Y`
- `ACC_Z`
- `TEMP`
- `EDA`
- `HR`
- `IBI`
- `ACC_MAG` (engineered from the accelerometer axes)

## Environment Setup

Create an environment and install dependencies:

```bash
pip install -r requirements.txt
```

Then open the notebook:

```bash
jupyter notebook sleep_stage_classification_pipeline.ipynb
```

Or run it in VS Code / JupyterLab and choose **Run All**.

## Outputs

When the notebook finishes, it produces:

- `submission.csv`: competition-ready predictions
- `artifacts/train_window_features.pkl`: cached train features
- `artifacts/test_window_features.pkl`: cached test features
- `artifacts/model_cv_results.csv`: cross-validation summary
- `artifacts/oof_predictions.csv`: out-of-fold predictions on train windows

These generated files are ignored by Git so the repository stays lightweight.

## Current Validation Snapshot

From the latest executed run in this workspace:

- `XGBoost (CUDA)`: OOF weighted F1 = `0.4643`
- `LightGBM (CPU)`: OOF weighted F1 = `0.4641`

The notebook currently selects the best model based on validation results and writes predictions for all test windows.

## Notes

- Set `FORCE_REBUILD_FEATURES = True` inside the notebook if you want to regenerate all cached features from scratch.
- The notebook is designed to be rerunnable after the dataset is placed in the expected folder structure.
- Dataset files are excluded from version control by design.
