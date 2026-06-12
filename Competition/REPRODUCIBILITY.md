# Reproducibility Notes

This folder contains a reproducible solution for the NFL Draft Prediction competition.

## Files

- `create_submission.py`: final training and prediction script.
- `input/train.csv`: training data provided by the competition.
- `input/test.csv`: test data provided by the competition.
- `input/sample_submission.csv`: required submission format.
- `output/submission.csv`: final generated prediction file.
- `output/cv_scores.csv`: local cross-validation scores.
- `requirements.txt`: Python packages needed to reproduce the result.
- `colab_reproduce.ipynb`: small Google Colab launcher notebook.

## Rules Compliance

- No external data is used.
- Predictions are generated automatically by machine learning models.
- No manual labeling or manual per-row editing is used.
- The script only reads the provided `input/train.csv`, `input/test.csv`, and `input/sample_submission.csv`.
- The target column is `Drafted`.
- Evaluation during development uses 5-fold stratified cross-validation with ROC-AUC.

## Reproducibility

The script sets a fixed seed:

```python
SEED = 42
```

The same seed is used in cross-validation and model random states. CatBoost is run with one thread to reduce nondeterminism:

```python
thread_count=1
```

Small numeric differences may still occur across package versions or platforms, but the workflow and output generation are reproducible.

## How to Run Locally or in Google Colab

From inside the `Competition` folder:

```bash
pip install -r requirements.txt
python create_submission.py
```

The script writes:

```text
output/submission.csv
output/cv_scores.csv
```

For Google Colab, open `colab_reproduce.ipynb`, update `COMPETITION_DIR` if needed, then run all cells.
