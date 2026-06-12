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
    AdaBoostClassifier,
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
from sklearn.tree import DecisionTreeClassifier

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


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
USE_GROUP_STATS = False
USE_INTERACTION_ENCODINGS = False

GROUP_STATS_COLS = [
    "Age",
    "Height",
    "Weight",
    "Sprint_40yd",
    "Vertical_Jump",
    "Bench_Press_Reps",
    "Broad_Jump",
    "Agility_3cone",
    "Shuttle",
    "BMI",
    "SPEED_SCORE",
]

GROUP_COLS = ["Position", "Position_Type", "Player_Type"]
INTERACTION_CATEGORICALS = [
    ("School", "Position"),
    ("Position", "Year"),
    ("Position_Type", "Year"),
    ("Player_Type", "Year"),
    ("Position", "Player_Type"),
]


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


def add_categorical_signal(train, pred, train_col, pred_col, y_train, name, smoothing=30.0):
    counts = train_col.astype(str).value_counts()
    denom = len(train_col)
    target_map, global_mean = smoothed_target_mapping(train_col, y_train, smoothing=smoothing)

    train_block = pd.DataFrame(
        {
            f"{name}_count": train_col.astype(str).map(counts).fillna(0),
            f"{name}_freq": train_col.astype(str).map(counts).fillna(0) / denom,
            f"{name}_te": train_col.astype(str).map(target_map).fillna(global_mean),
        },
        index=train.index,
    )
    pred_block = pd.DataFrame(
        {
            f"{name}_count": pred_col.astype(str).map(counts).fillna(0),
            f"{name}_freq": pred_col.astype(str).map(counts).fillna(0) / denom,
            f"{name}_te": pred_col.astype(str).map(target_map).fillna(global_mean),
        },
        index=pred.index,
    )
    return train_block, pred_block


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

    if USE_GROUP_STATS:
        for group_col in GROUP_COLS:
            for stat_col in GROUP_STATS_COLS:
                group_mean = train_num.groupby(train[group_col].astype(str))[stat_col].mean()
                train_group_mean = train[group_col].astype(str).map(group_mean).fillna(train_num[stat_col].mean())
                pred_group_mean = pred[group_col].astype(str).map(group_mean).fillna(train_num[stat_col].mean())
                train_num[f"{stat_col}_minus_{group_col}_mean"] = train_num[stat_col] - train_group_mean
                pred_num[f"{stat_col}_minus_{group_col}_mean"] = pred_num[stat_col] - pred_group_mean
                train_num[f"{stat_col}_over_{group_col}_mean"] = train_num[stat_col] / train_group_mean.replace(0, np.nan)
                pred_num[f"{stat_col}_over_{group_col}_mean"] = pred_num[stat_col] / pred_group_mean.replace(0, np.nan)

    train_num = train_num.replace([np.inf, -np.inf], np.nan).fillna(0)
    pred_num = pred_num.replace([np.inf, -np.inf], np.nan).fillna(0)

    feature_blocks_train.append(train_num)
    feature_blocks_pred.append(pred_num)

    for c in CATEGORICAL_COLS:
        train_block, pred_block = add_categorical_signal(
            train, pred, train[c], pred[c], y_train, c, smoothing=25.0
        )
        feature_blocks_train.append(train_block)
        feature_blocks_pred.append(pred_block)

    if USE_INTERACTION_ENCODINGS:
        for left, right in INTERACTION_CATEGORICALS:
            train_col = train[left].astype(str) + "__" + train[right].astype(str)
            pred_col = pred[left].astype(str) + "__" + pred[right].astype(str)
            name = f"{left}_{right}"
            train_block, pred_block = add_categorical_signal(
                train, pred, train_col, pred_col, y_train, name, smoothing=35.0
            )
            feature_blocks_train.append(train_block)
            feature_blocks_pred.append(pred_block)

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
    models = {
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
        "adaboost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=20,
                random_state=SEED,
            ),
            n_estimators=450,
            learning_rate=0.10,
            random_state=SEED,
        ),
    }
    if LGBMClassifier is not None:
        models.update(
            {
                "lightgbm": LGBMClassifier(
                    objective="binary",
                    n_estimators=450,
                    learning_rate=0.018,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=45,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_alpha=0.25,
                    reg_lambda=3.0,
                    random_state=SEED,
                    n_jobs=1,
                    verbose=-1,
                ),
                "lightgbm_deeper": LGBMClassifier(
                    objective="binary",
                    n_estimators=300,
                    learning_rate=0.025,
                    num_leaves=31,
                    max_depth=5,
                    min_child_samples=35,
                    subsample=0.8,
                    colsample_bytree=0.75,
                    reg_alpha=0.1,
                    reg_lambda=4.0,
                    random_state=SEED + 7,
                    n_jobs=1,
                    verbose=-1,
                ),
            }
        )
    if CatBoostClassifier is not None:
        models["catboost"] = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="AUC",
            iterations=700,
            learning_rate=0.025,
            depth=4,
            l2_leaf_reg=7.0,
            random_strength=0.8,
            subsample=0.85,
            bootstrap_type="Bernoulli",
            random_seed=SEED,
            thread_count=1,
            allow_writing_files=False,
            verbose=False,
        )
    return models


def prepare_catboost_raw(train_part, pred_part):
    train = add_numeric_features(train_part)
    pred = add_numeric_features(pred_part)

    for c in MISSING_SIGNAL_COLS:
        train[f"{c}_missing"] = train[c].isna().astype(int)
        pred[f"{c}_missing"] = pred[c].isna().astype(int)

    numeric_cols = train.select_dtypes(include=[np.number]).columns
    numeric_cols = [c for c in numeric_cols if c not in [TARGET, ID_COL]]
    medians = train[numeric_cols].median(numeric_only=True)

    for df in [train, pred]:
        for c in CATEGORICAL_COLS:
            df[c] = df[c].astype(str).fillna("missing")
        df[numeric_cols] = df[numeric_cols].fillna(medians).fillna(0)

    feature_cols = [c for c in train.columns if c not in [TARGET, ID_COL]]
    X_train = train[feature_cols].copy()
    X_pred = pred[feature_cols].copy()
    cat_feature_indices = [X_train.columns.get_loc(c) for c in CATEGORICAL_COLS]
    return X_train, X_pred, cat_feature_indices


def catboost_raw_cv_predict(train, test, y, skf, label="raw_catboost", overrides=None):
    if CatBoostClassifier is None:
        return None, None, None

    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 450,
        "learning_rate": 0.035,
        "depth": 4,
        "l2_leaf_reg": 10.0,
        "random_strength": 1.0,
        "random_seed": SEED,
        "thread_count": 1,
        "allow_writing_files": False,
        "verbose": False,
    }
    if overrides:
        params.update(overrides)

    oof = np.zeros(len(train))
    test_pred = np.zeros(len(test))
    fold_aucs = []

    print(f"\n{label}")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(train, y), start=1):
        tr = train.iloc[tr_idx].copy()
        va = train.iloc[va_idx].copy()
        y_tr = y.iloc[tr_idx]
        y_va = y.iloc[va_idx]

        X_tr, X_va, cat_features = prepare_catboost_raw(tr.drop(columns=[TARGET]), va.drop(columns=[TARGET]))
        _, X_test, _ = prepare_catboost_raw(tr.drop(columns=[TARGET]), test.copy())

        model = CatBoostClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            cat_features=cat_features,
            eval_set=(X_va, y_va),
            use_best_model=True,
            early_stopping_rounds=60,
        )

        va_pred = model.predict_proba(X_va)[:, 1]
        te_pred = model.predict_proba(X_test)[:, 1]
        oof[va_idx] = va_pred
        test_pred += te_pred / skf.n_splits

        score = roc_auc_score(y_va, va_pred)
        fold_aucs.append(score)
        print(f"  fold {fold} AUC={score:.5f}")

    auc = roc_auc_score(y, oof)
    print(f"  {label} OOF AUC={auc:.5f}")
    return oof, test_pred, fold_aucs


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

    raw_catboost_configs = [
        ("raw_catboost", {}),
        (
            "raw_catboost_d3",
            {
                "iterations": 650,
                "learning_rate": 0.035,
                "depth": 3,
                "l2_leaf_reg": 8.0,
                "random_strength": 0.8,
                "random_seed": SEED + 11,
            },
        ),
    ]
    for label, overrides in raw_catboost_configs:
        cb_oof, cb_test_pred, cb_fold_scores = catboost_raw_cv_predict(
            train, test, y, skf, label=label, overrides=overrides
        )
        if cb_oof is not None:
            oof_predictions[label] = cb_oof
            test_predictions[label] = cb_test_pred
            fold_scores[label] = cb_fold_scores

    rows = []
    for name in oof_predictions:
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

    ensemble_candidates = []
    ranked_models = score_table["model"].tolist()
    for top_n, weights in [
        (3, [0.45, 0.35, 0.20]),
        (4, [0.35, 0.30, 0.20, 0.15]),
        (5, [0.30, 0.25, 0.20, 0.15, 0.10]),
        (6, [0.28, 0.22, 0.18, 0.14, 0.10, 0.08]),
    ]:
        names = ranked_models[:top_n]
        if len(names) < top_n:
            continue
        w = np.array(weights[:top_n], dtype=float)
        w = w / w.sum()
        oof = np.zeros(len(train))
        pred = np.zeros(len(test))
        for weight, name in zip(w, names):
            oof += weight * oof_predictions[name]
            pred += weight * test_predictions[name]
        ensemble_candidates.append((f"weighted_top{top_n}_ensemble", roc_auc_score(y, oof), pred))

    best_ensemble_name, ensemble_auc, ensemble_test = max(ensemble_candidates, key=lambda item: item[1])
    score_table = pd.concat(
        [
            score_table,
            pd.DataFrame(
                [
                    {
                        "model": best_ensemble_name,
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
    if best_name == best_ensemble_name:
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
