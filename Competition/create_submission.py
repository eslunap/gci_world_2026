from pathlib import Path
import sys
import warnings

WORK_DIR = Path(__file__).resolve().parent
LOCAL_PACKAGES = WORK_DIR / ".packages"
if LOCAL_PACKAGES.exists():
    sys.path.append(str(LOCAL_PACKAGES))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore")

SEED = 42
TARGET = "Drafted"
ID_COL = "Id"
INPUT_DIR = WORK_DIR / "input"
OUTPUT_DIR = WORK_DIR / "output"

NUMERIC_COLS = [
    "Year",
    "Age",
    "Height",
    "Weight",
    "Sprint_40yd",
    "Vertical_Jump",
    "Bench_Press_Reps",
    "Broad_Jump",
    "Agility_3cone",
    "Shuttle",
]

MISSING_SIGNAL_COLS = [
    "Age",
    "Sprint_40yd",
    "Vertical_Jump",
    "Bench_Press_Reps",
    "Broad_Jump",
    "Agility_3cone",
    "Shuttle",
]

CATEGORICAL_COLS = ["School", "Player_Type", "Position_Type", "Position"]
LOW_CARDINALITY_COLS = ["Player_Type", "Position_Type", "Position"]


def add_numeric_features(df):
    out = df.copy()

    out["BMI"] = out["Weight"] / np.square(out["Height"])
    out["SPEED_SCORE"] = (out["Weight"] * 200.0) / np.power(out["Sprint_40yd"], 4)
    out["EXPLOSIVENESS_RAW"] = out["Vertical_Jump"] + out["Broad_Jump"]
    out["AGILITY_SUM"] = out["Agility_3cone"] + out["Shuttle"]
    out["AGILITY_RATIO"] = out["Agility_3cone"] / out["Shuttle"].where(out["Shuttle"] > 0)
    out["POWER_WEIGHT"] = (out["Vertical_Jump"] * out["Bench_Press_Reps"]) / out["Weight"]
    out["JUMP_PER_HEIGHT"] = out["Broad_Jump"] / out["Height"]
    out["WEIGHT_SPEED"] = out["Weight"] / out["Sprint_40yd"]
    out["AGE_YEAR"] = out["Age"] * out["Year"]

    return out.replace([np.inf, -np.inf], np.nan)


def smoothed_target_mapping(train_col, y, smoothing=20.0):
    global_mean = float(y.mean())
    grouped = pd.DataFrame({"cat": train_col.astype(str), "target": y}).groupby("cat")["target"]
    stats = grouped.agg(["mean", "count"])
    smooth = (stats["mean"] * stats["count"] + global_mean * smoothing) / (
        stats["count"] + smoothing
    )
    return smooth, global_mean


def make_features(train_part, pred_part, y_train):
    train = add_numeric_features(train_part)
    pred = add_numeric_features(pred_part)

    feature_blocks_train = []
    feature_blocks_pred = []

    numeric_feature_cols = [c for c in train.columns if c not in CATEGORICAL_COLS + [TARGET]]
    numeric_feature_cols = [c for c in numeric_feature_cols if c != ID_COL]

    train_num = train[numeric_feature_cols].copy()
    pred_num = pred[numeric_feature_cols].copy()

    for c in MISSING_SIGNAL_COLS:
        train_num[f"{c}_missing"] = train[c].isna().astype(int)
        pred_num[f"{c}_missing"] = pred[c].isna().astype(int)

    medians = train_num.median(numeric_only=True)
    train_num = train_num.fillna(medians)
    pred_num = pred_num.fillna(medians)
    pred_num = pred_num.fillna(0)

    feature_blocks_train.append(train_num)
    feature_blocks_pred.append(pred_num)

    for c in CATEGORICAL_COLS:
        counts = train[c].astype(str).value_counts()
        denom = len(train)
        feature_blocks_train.append(
            pd.DataFrame(
                {
                    f"{c}_count": train[c].astype(str).map(counts).fillna(0),
                    f"{c}_freq": train[c].astype(str).map(counts).fillna(0) / denom,
                },
                index=train.index,
            )
        )
        feature_blocks_pred.append(
            pd.DataFrame(
                {
                    f"{c}_count": pred[c].astype(str).map(counts).fillna(0),
                    f"{c}_freq": pred[c].astype(str).map(counts).fillna(0) / denom,
                },
                index=pred.index,
            )
        )

        target_map, global_mean = smoothed_target_mapping(train[c], y_train)
        feature_blocks_train.append(
            pd.DataFrame({f"{c}_te": train[c].astype(str).map(target_map).fillna(global_mean)}, index=train.index)
        )
        feature_blocks_pred.append(
            pd.DataFrame({f"{c}_te": pred[c].astype(str).map(target_map).fillna(global_mean)}, index=pred.index)
        )

    train_low = train[LOW_CARDINALITY_COLS].astype(str)
    pred_low = pred[LOW_CARDINALITY_COLS].astype(str)
    train_dummies = pd.get_dummies(train_low, columns=LOW_CARDINALITY_COLS, dtype=float)
    pred_dummies = pd.get_dummies(pred_low, columns=LOW_CARDINALITY_COLS, dtype=float)
    pred_dummies = pred_dummies.reindex(columns=train_dummies.columns, fill_value=0)
    feature_blocks_train.append(train_dummies.set_index(train.index))
    feature_blocks_pred.append(pred_dummies.set_index(pred.index))

    X_train = pd.concat(feature_blocks_train, axis=1)
    X_pred = pd.concat(feature_blocks_pred, axis=1)
    X_pred = X_pred.reindex(columns=X_train.columns, fill_value=0)

    return X_train.astype(float), X_pred.astype(float)


def get_models():
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.08, max_iter=3000, class_weight="balanced", random_state=SEED),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=700,
            max_depth=9,
            min_samples_leaf=4,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=900,
            max_depth=8,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.025,
            max_depth=3,
            subsample=0.85,
            random_state=SEED,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.035,
            max_leaf_nodes=15,
            l2_regularization=0.2,
            random_state=SEED,
        ),
    }


def cross_validate_and_predict(train, test):
    y = train[TARGET].astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = get_models()

    oof_predictions = {name: np.zeros(len(train)) for name in models}
    test_predictions = {name: np.zeros(len(test)) for name in models}
    fold_scores = {name: [] for name in models}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train, y), start=1):
        tr = train.iloc[tr_idx].copy()
        va = train.iloc[va_idx].copy()
        y_tr = y.iloc[tr_idx]
        y_va = y.iloc[va_idx]

        X_tr, X_va = make_features(tr, va, y_tr)
        _, X_test = make_features(tr, test.copy(), y_tr)

        print(f"\nFold {fold}")
        for name, model in models.items():
            fitted = clone(model)
            fitted.fit(X_tr, y_tr)
            va_pred = fitted.predict_proba(X_va)[:, 1]
            te_pred = fitted.predict_proba(X_test)[:, 1]

            oof_predictions[name][va_idx] = va_pred
            test_predictions[name] += te_pred / skf.n_splits
            score = roc_auc_score(y_va, va_pred)
            fold_scores[name].append(score)
            print(f"  {name:23s} AUC={score:.5f}")

    rows = []
    for name in models:
        auc = roc_auc_score(y, oof_predictions[name])
        rows.append(
            {
                "model": name,
                "oof_auc": auc,
                "fold_mean": float(np.mean(fold_scores[name])),
                "fold_std": float(np.std(fold_scores[name])),
            }
        )

    score_table = pd.DataFrame(rows).sort_values("oof_auc", ascending=False)

    top_models = score_table.head(4)["model"].tolist()
    rank_weights = np.array([0.35, 0.30, 0.20, 0.15])[: len(top_models)]
    rank_weights = rank_weights / rank_weights.sum()

    ensemble_oof = np.zeros(len(train))
    ensemble_test = np.zeros(len(test))
    for weight, name in zip(rank_weights, top_models):
        ensemble_oof += weight * oof_predictions[name]
        ensemble_test += weight * test_predictions[name]

    ensemble_auc = roc_auc_score(y, ensemble_oof)
    score_table = pd.concat(
        [
            score_table,
            pd.DataFrame(
                [
                    {
                        "model": "weighted_top4_ensemble",
                        "oof_auc": ensemble_auc,
                        "fold_mean": np.nan,
                        "fold_std": np.nan,
                    }
                ]
            ),
        ],
        ignore_index=True,
    ).sort_values("oof_auc", ascending=False)

    best_name = score_table.iloc[0]["model"]
    if best_name == "weighted_top4_ensemble":
        final_pred = ensemble_test
    else:
        final_pred = test_predictions[best_name]

    return score_table, np.clip(final_pred, 0, 1)


def main():
    train = pd.read_csv(INPUT_DIR / "train.csv")
    test = pd.read_csv(INPUT_DIR / "test.csv")
    sample_submission = pd.read_csv(INPUT_DIR / "sample_submission.csv")

    score_table, test_pred = cross_validate_and_predict(train, test)

    OUTPUT_DIR.mkdir(exist_ok=True)
    score_path = OUTPUT_DIR / "cv_scores.csv"
    score_table.to_csv(score_path, index=False)

    submission = sample_submission.copy()
    submission["Drafted"] = test_pred
    submission_path = OUTPUT_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False)

    print("\nValidation summary")
    print(score_table.to_string(index=False))
    print(f"\nSaved scores to: {score_path}")
    print(f"Saved submission to: {submission_path}")
    print(submission.head().to_string(index=False))


if __name__ == "__main__":
    main()
