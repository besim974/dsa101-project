"""
Stage 3 · Part 2: Non-Linear Tree Ensemble Models, Optuna Tuning & Threshold Optimization
(M. Besim Güçlü — Machine Learning & Validation Lead)
DSA 101 Introduction to Data Science · Team Fun_Society

Trains, tunes, calibrates, and evaluates strictly zero-leakage Day-30 tree models using
the shared student-grouped splits (outputs/splits.csv, random_state=42):
  1. M5_Day30_RandomForest : Regularized Random Forest (missingness-preserving imputer + OHE)
  2. M6_Day30_LightGBM     : Optuna-tuned LightGBM (native NaN handling + 5-fold CV early stopping)
  3. M7_Day30_XGBoost      : Optuna-tuned XGBoost  (native NaN handling + 5-fold CV early stopping)

Evaluated on BOTH cohorts:
  - day30_active (primary operational cohort: students still enrolled at Day 30, N = 27,466)
  - all          (full OULAD cohort, N = 32,593, for direct comparison with Stage 2 Checkpoint)

Outputs:
  - outputs/gbdt_metrics.csv
  - outputs/model_comparison_table.csv   (unified Part 1 + Part 2 comparison)
  - outputs/best_hyperparams.json
  - outputs/test_predictions.csv         (primary day30_active held-out test set for Part 3 Fairness)
  - outputs/test_predictions_all_cohort.csv
  - outputs/shap_bundle.joblib           (standardized best-model bundle for Part 3 TreeSHAP)
  - outputs/best_model.joblib            (mirror copy of best-model bundle)
  - outputs/roc_pr_calibration.png       (2x2 diagnostic figure: ROC, PR, Calibration, Confusion Matrix)
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_JOBS = min(4, os.cpu_count() or 4)
_LGB_FIT_PARAMS = inspect.signature(lgb.LGBMClassifier.fit).parameters
_USE_LGB_EVAL_XY = "eval_X" in _LGB_FIT_PARAMS and "eval_y" in _LGB_FIT_PARAMS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BEST_MODEL_PATH,
    DAY30_ALL_CAT_COLS,
    DAY30_ALL_FEATURES,
    DAY30_ALL_NUM_COLS,
    DEMOGRAPHIC_CAT_COLS,
    DEMOGRAPHIC_NUM_COLS,
    KEY_COLS,
    N_CV_FOLDS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    SHAP_BUNDLE_PATH,
    TARGET_COL,
    assert_no_leakage,
    load_master_with_splits,
    save_model_bundle,
)

# Optuna trial budgets (balanced speed & thoroughness on 22k-26k rows with 5-fold CV)
N_TRIALS_LGBM = 18
N_TRIALS_XGB = 15


def _fit_lgb_with_early_stopping(clf: lgb.LGBMClassifier, X_tr, y_tr, X_va, y_va) -> None:
    callbacks = [lgb.early_stopping(stopping_rounds=35, verbose=False)]
    if _USE_LGB_EVAL_XY:
        clf.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va, callbacks=callbacks)
    else:
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=callbacks)


# ------------------------------------------------------------------
# Preprocessors (Strict Fit-on-Train-Only)
# ------------------------------------------------------------------
def _clean_feature_names(raw_names: list[str]) -> list[str]:
    """Produce clean, readable feature names without sklearn transformer prefixes."""
    cleaned = []
    for name in raw_names:
        # Strip ColumnTransformer prefixes ('num__', 'cat__')
        if "__" in name:
            name = name.split("__", 1)[1]
        name = name.replace("<=", "_plus").replace("<", "_lt_").replace(">", "_gt_")
        cleaned.append(name)
    return cleaned


def build_gbdt_preprocessor(
    cat_cols: list[str] = DAY30_ALL_CAT_COLS,
    num_cols: list[str] = DAY30_ALL_NUM_COLS,
) -> ColumnTransformer:
    """
    Preprocessor for LightGBM & XGBoost:
      - Uses built-in 'passthrough' for numeric columns so NaNs stay intact natively
        and joblib bundles unpickle cleanly in any script (zero __main__ references).
      - One-hot encodes categorical columns cleanly for exact TreeSHAP attribution.
    """
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(num_cols)),
            ("cat", cat_pipe, list(cat_cols)),
        ],
        remainder="drop",
    )


def build_rf_preprocessor(
    cat_cols: list[str] = DAY30_ALL_CAT_COLS,
    num_cols: list[str] = DAY30_ALL_NUM_COLS,
) -> ColumnTransformer:
    """
    Preprocessor for Random Forest:
      - Median imputation + missing-value indicator flags so RF captures missingness patterns.
      - One-hot encoding for categorical features.
    """
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(num_cols)),
            ("cat", cat_pipe, list(cat_cols)),
        ],
        remainder="drop",
    )


# ------------------------------------------------------------------
# Metrics, Bootstrap CIs, Calibration ECE & Threshold Tuning
# ------------------------------------------------------------------
def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            aucs[i] = np.nan
        else:
            aucs[i] = roc_auc_score(y_true[idx], y_prob[idx])
    aucs = aucs[~np.isnan(aucs)]
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute standard 10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            acc_b = float(np.mean(y_true[mask]))
            conf_b = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc_b - conf_b)
    return float(ece)


def find_optimal_fbeta_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, beta: float = 1.0
) -> float:
    """Select decision threshold strictly on training OOF probabilities."""
    thresholds = np.linspace(0.15, 0.85, 141)
    best_t, best_score = 0.50, -1.0
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        score = fbeta_score(y_true, preds, beta=beta, zero_division=0)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def compute_threshold_stats(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict:
    preds = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "fpr": fpr,
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "f2": float(fbeta_score(y_true, preds, beta=2.0, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def summarize_model_metrics(
    cohort: str,
    model_name: str,
    n_train: int,
    n_test: int,
    cv_stats: dict,
    y_train: np.ndarray,
    oof_prob: np.ndarray,
    y_test: np.ndarray,
    test_prob: np.ndarray,
    train_time_sec: float,
) -> dict:
    ci_low, ci_high = bootstrap_auc_ci(y_test, test_prob)
    t_f1 = find_optimal_fbeta_threshold(y_train, oof_prob, beta=1.0)
    t_f2 = find_optimal_fbeta_threshold(y_train, oof_prob, beta=2.0)

    s_05 = compute_threshold_stats(y_test, test_prob, 0.50)
    s_f1 = compute_threshold_stats(y_test, test_prob, t_f1)
    s_f2 = compute_threshold_stats(y_test, test_prob, t_f2)

    return {
        "cohort": cohort,
        "model_family": "Tree_Ensemble",
        "model": model_name,
        "n_train": n_train,
        "n_test": n_test,
        **cv_stats,
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_roc_auc_ci_low": ci_low,
        "test_roc_auc_ci_high": ci_high,
        "test_pr_auc": float(average_precision_score(y_test, test_prob)),
        "test_brier_score": float(brier_score_loss(y_test, test_prob)),
        "test_log_loss": float(log_loss(y_test, test_prob)),
        "test_ece": expected_calibration_error(y_test, test_prob),
        "test_accuracy_05": s_05["accuracy"],
        "test_f1_05": s_05["f1"],
        "test_precision_05": s_05["precision"],
        "test_recall_05": s_05["recall"],
        "test_fpr_05": s_05["fpr"],
        "cv_opt_threshold_f1": t_f1,
        "test_f1_opt": s_f1["f1"],
        "test_precision_f1_opt": s_f1["precision"],
        "test_recall_f1_opt": s_f1["recall"],
        "test_fpr_f1_opt": s_f1["fpr"],
        "cv_opt_threshold_f2": t_f2,
        "test_f2_opt": s_f2["f2"],
        "test_precision_f2_opt": s_f2["precision"],
        "test_recall_f2_opt": s_f2["recall"],
        "test_fpr_f2_opt": s_f2["fpr"],
        "train_time_sec": round(train_time_sec, 2),
    }


# ------------------------------------------------------------------
# Pre-cached Fold Matrices (Zero Leakage Across Optuna Trials)
# ------------------------------------------------------------------
def build_fold_cache(
    train_df: pd.DataFrame,
    preprocessor_factory,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fit preprocessor strictly inside each training fold once and reuse across CV tuning."""
    X_train = train_df[DAY30_ALL_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy()
    folds = train_df["cv_fold"].to_numpy()

    cache = []
    for fold_id in range(N_CV_FOLDS):
        tr_mask = folds != fold_id
        va_mask = folds == fold_id
        pre = preprocessor_factory()
        X_tr_f = pre.fit_transform(X_train.iloc[tr_mask], y_train[tr_mask])
        X_va_f = pre.transform(X_train.iloc[va_mask])
        cache.append((va_mask, X_tr_f, y_train[tr_mask], X_va_f, y_train[va_mask]))
    return cache


# ------------------------------------------------------------------
# Model 5: Random Forest (CV Grid Selection)
# ------------------------------------------------------------------
def train_random_forest(
    cohort: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    t0 = time.perf_counter()
    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()
    fold_cache = build_fold_cache(train_df, build_rf_preprocessor)

    param_grid = [
        {"max_depth": 12, "min_samples_leaf": 10, "max_features": "sqrt"},
        {"max_depth": 16, "min_samples_leaf": 5, "max_features": "sqrt"},
        {"max_depth": 20, "min_samples_leaf": 5, "max_features": 0.35},
        {"max_depth": None, "min_samples_leaf": 8, "max_features": 0.35},
        {"max_depth": 16, "min_samples_leaf": 15, "max_features": 0.50},
    ]

    best_auc = -1.0
    best_params = None
    best_cv_stats = None
    best_oof = None

    for params in param_grid:
        oof = np.zeros(len(train_df), dtype=float)
        aucs, prs, briers = [], [], []
        for va_mask, X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
            clf = RandomForestClassifier(
                n_estimators=200,
                random_state=RANDOM_STATE,
                n_jobs=N_JOBS,
                **params,
            )
            clf.fit(X_tr_f, y_tr_f)
            va_prob = clf.predict_proba(X_va_f)[:, 1]
            oof[va_mask] = va_prob
            aucs.append(roc_auc_score(y_va_f, va_prob))
            prs.append(average_precision_score(y_va_f, va_prob))
            briers.append(brier_score_loss(y_va_f, va_prob))

        mean_auc = float(np.mean(aucs))
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_params = {**params, "n_estimators": 400}
            best_oof = oof
            best_cv_stats = {
                "cv_roc_auc_mean": mean_auc,
                "cv_roc_auc_std": float(np.std(aucs)),
                "cv_pr_auc_mean": float(np.mean(prs)),
                "cv_pr_auc_std": float(np.std(prs)),
                "cv_brier_mean": float(np.mean(briers)),
                "cv_brier_std": float(np.std(briers)),
            }

    # Refit best Random Forest on full training set
    pre = build_rf_preprocessor()
    estimator = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        **best_params,
    )
    pipe = Pipeline([("pre", pre), ("clf", estimator)])
    pipe.fit(train_df[DAY30_ALL_FEATURES], y_train)
    test_prob = pipe.predict_proba(test_df[DAY30_ALL_FEATURES])[:, 1]
    feature_names = _clean_feature_names(list(pre.get_feature_names_out()))

    elapsed = time.perf_counter() - t0
    metrics = summarize_model_metrics(
        cohort, "M5_Day30_RandomForest", len(train_df), len(test_df),
        best_cv_stats, y_train, best_oof, y_test, test_prob, elapsed,
    )
    return {
        "metrics": metrics,
        "best_params": best_params,
        "pipeline": pipe,
        "preprocessor": pre,
        "estimator": estimator,
        "feature_names": feature_names,
        "oof_prob": best_oof,
        "test_prob": test_prob,
    }


# ------------------------------------------------------------------
# Model 6: Optuna-Tuned LightGBM
# ------------------------------------------------------------------
def train_lightgbm(
    cohort: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fold_cache: list,
    n_trials: int = N_TRIALS_LGBM,
) -> dict:
    t0 = time.perf_counter()
    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "n_estimators": 1000,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 79),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 120),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS,
            "verbose": -1,
        }
        fold_aucs = []
        best_iters = []
        for _, X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
            clf = lgb.LGBMClassifier(**params)
            _fit_lgb_with_early_stopping(clf, X_tr_f, y_tr_f, X_va_f, y_va_f)
            va_prob = clf.predict_proba(X_va_f)[:, 1]
            fold_aucs.append(roc_auc_score(y_va_f, va_prob))
            best_iters.append(clf.best_iteration_ or params["n_estimators"])

        trial.set_user_attr("mean_best_iter", float(np.mean(best_iters)))
        return float(np.mean(fold_aucs))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_hp = dict(study.best_trial.params)
    best_n_estimators = max(50, int(round(study.best_trial.user_attrs["mean_best_iter"] * 1.1)))

    # Re-evaluate best config across 5 folds to capture clean OOF predictions & CV stats
    oof = np.zeros(len(train_df), dtype=float)
    aucs, prs, briers = [], [], []
    eval_params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 1000,
        "subsample_freq": 1,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
        "verbose": -1,
        **best_hp,
    }
    for va_mask, X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
        clf = lgb.LGBMClassifier(**eval_params)
        _fit_lgb_with_early_stopping(clf, X_tr_f, y_tr_f, X_va_f, y_va_f)
        va_prob = clf.predict_proba(X_va_f)[:, 1]
        oof[va_mask] = va_prob
        aucs.append(roc_auc_score(y_va_f, va_prob))
        prs.append(average_precision_score(y_va_f, va_prob))
        briers.append(brier_score_loss(y_va_f, va_prob))

    cv_stats = {
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_std": float(np.std(aucs)),
        "cv_pr_auc_mean": float(np.mean(prs)),
        "cv_pr_auc_std": float(np.std(prs)),
        "cv_brier_mean": float(np.mean(briers)),
        "cv_brier_std": float(np.std(briers)),
    }

    # Final refit on full training set using optimal CV iteration count
    final_params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": best_n_estimators,
        "subsample_freq": 1,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
        "verbose": -1,
        **best_hp,
    }
    pre = build_gbdt_preprocessor()
    estimator = lgb.LGBMClassifier(**final_params)
    pipe = Pipeline([("pre", pre), ("clf", estimator)])
    pipe.fit(train_df[DAY30_ALL_FEATURES], y_train)
    test_prob = pipe.predict_proba(test_df[DAY30_ALL_FEATURES])[:, 1]
    feature_names = _clean_feature_names(list(pre.get_feature_names_out()))

    elapsed = time.perf_counter() - t0
    metrics = summarize_model_metrics(
        cohort, "M6_Day30_LightGBM", len(train_df), len(test_df),
        cv_stats, y_train, oof, y_test, test_prob, elapsed,
    )
    return {
        "metrics": metrics,
        "best_params": {**best_hp, "n_estimators": best_n_estimators},
        "pipeline": pipe,
        "preprocessor": pre,
        "estimator": estimator,
        "feature_names": feature_names,
        "oof_prob": oof,
        "test_prob": test_prob,
    }


# ------------------------------------------------------------------
# Model 7: Optuna-Tuned XGBoost
# ------------------------------------------------------------------
def train_xgboost(
    cohort: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fold_cache: list,
    n_trials: int = N_TRIALS_XGB,
) -> dict:
    t0 = time.perf_counter()
    y_train = train_df[TARGET_COL].to_numpy()
    y_test = test_df[TARGET_COL].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "n_estimators": 1000,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 25.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "gamma": trial.suggest_float("gamma", 1e-4, 3.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 25.0, log=True),
            "early_stopping_rounds": 35,
            "random_state": RANDOM_STATE,
            "n_jobs": N_JOBS,
            "verbosity": 0,
        }
        fold_aucs = []
        best_iters = []
        for _, X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
            clf = xgb.XGBClassifier(**params)
            clf.fit(X_tr_f, y_tr_f, eval_set=[(X_va_f, y_va_f)], verbose=False)
            va_prob = clf.predict_proba(X_va_f)[:, 1]
            fold_aucs.append(roc_auc_score(y_va_f, va_prob))
            best_iters.append((clf.best_iteration + 1) if clf.best_iteration is not None else 300)

        trial.set_user_attr("mean_best_iter", float(np.mean(best_iters)))
        return float(np.mean(fold_aucs))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE + 7)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_hp = dict(study.best_trial.params)
    best_n_estimators = max(50, int(round(study.best_trial.user_attrs["mean_best_iter"] * 1.1)))

    # Re-evaluate best config across 5 folds to capture clean OOF predictions & CV stats
    oof = np.zeros(len(train_df), dtype=float)
    aucs, prs, briers = [], [], []
    eval_params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "n_estimators": 1000,
        "early_stopping_rounds": 35,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
        "verbosity": 0,
        **best_hp,
    }
    for va_mask, X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
        clf = xgb.XGBClassifier(**eval_params)
        clf.fit(X_tr_f, y_tr_f, eval_set=[(X_va_f, y_va_f)], verbose=False)
        va_prob = clf.predict_proba(X_va_f)[:, 1]
        oof[va_mask] = va_prob
        aucs.append(roc_auc_score(y_va_f, va_prob))
        prs.append(average_precision_score(y_va_f, va_prob))
        briers.append(brier_score_loss(y_va_f, va_prob))

    cv_stats = {
        "cv_roc_auc_mean": float(np.mean(aucs)),
        "cv_roc_auc_std": float(np.std(aucs)),
        "cv_pr_auc_mean": float(np.mean(prs)),
        "cv_pr_auc_std": float(np.std(prs)),
        "cv_brier_mean": float(np.mean(briers)),
        "cv_brier_std": float(np.std(briers)),
    }

    # Final refit on full training set using optimal CV iteration count
    final_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "n_estimators": best_n_estimators,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
        "verbosity": 0,
        **best_hp,
    }
    pre = build_gbdt_preprocessor()
    estimator = xgb.XGBClassifier(**final_params)
    pipe = Pipeline([("pre", pre), ("clf", estimator)])
    pipe.fit(train_df[DAY30_ALL_FEATURES], y_train)
    test_prob = pipe.predict_proba(test_df[DAY30_ALL_FEATURES])[:, 1]
    feature_names = _clean_feature_names(list(pre.get_feature_names_out()))

    elapsed = time.perf_counter() - t0
    metrics = summarize_model_metrics(
        cohort, "M7_Day30_XGBoost", len(train_df), len(test_df),
        cv_stats, y_train, oof, y_test, test_prob, elapsed,
    )
    return {
        "metrics": metrics,
        "best_params": {**best_hp, "n_estimators": best_n_estimators},
        "pipeline": pipe,
        "preprocessor": pre,
        "estimator": estimator,
        "feature_names": feature_names,
        "oof_prob": oof,
        "test_prob": test_prob,
    }


# ------------------------------------------------------------------
# Baseline Reference Curves (for side-by-side ROC/PR/Calibration Plot)
# ------------------------------------------------------------------
def get_baseline_reference_probs(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Quickly refit Part 1 M1 (Demographic) and M2 (Day-30 Ridge) on day30_active for plotting."""
    from importlib.machinery import SourceFileLoader

    mod = SourceFileLoader(
        "part1_baselines", str(PROJECT_ROOT / "src" / "01_econometric_baselines.py")
    ).load_module()

    y_tr = train_df[TARGET_COL].to_numpy()
    refs = {}
    for name, c_cols, n_cols, c_val in [
        ("M1_Demographic_Baseline", DEMOGRAPHIC_CAT_COLS, DEMOGRAPHIC_NUM_COLS, 10.0),
        ("M2_Day30_Ridge_L2", DAY30_ALL_CAT_COLS, DAY30_ALL_NUM_COLS, 3.0),
    ]:
        pre = mod.build_preprocessor(c_cols, n_cols, include_interactions=False)
        clf = mod.make_logistic_regression(C=c_val, l1_ratio=0.0)
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(train_df[c_cols + n_cols], y_tr)
        refs[name] = pipe.predict_proba(test_df[c_cols + n_cols])[:, 1]
    return refs


# ------------------------------------------------------------------
# 2x2 Diagnostic Figure: ROC, PR, Calibration, Confusion Matrix
# ------------------------------------------------------------------
def plot_diagnostics(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    best_model_name: str,
    best_metrics: dict,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": "DejaVu Sans",
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.9,
            "grid.color": "#e5e5e5",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )

    styles = {
        "M1_Demographic_Baseline": ("Demographic Baseline (M1)", "#8c8c8c", "--", 1.8),
        "M2_Day30_Ridge_L2": ("Day-30 Ridge L2 (M2)", "#1f77b4", "-.", 2.0),
        "M5_Day30_RandomForest": ("Day-30 Random Forest (M5)", "#ff7f0e", "-", 2.1),
        "M6_Day30_LightGBM": ("Day-30 LightGBM (M6)", "#2ca02c", "-", 2.6),
        "M7_Day30_XGBoost": ("Day-30 XGBoost (M7)", "#d62728", "-", 2.4),
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5), dpi=300)

    # Panel A: ROC Curves
    ax_roc = axes[0, 0]
    ax_roc.plot([0, 1], [0, 1], color="#bbbbbb", linestyle=":", linewidth=1.2, label="Random Chance (0.500)")
    for key, prob in model_probs.items():
        label, color, ls, lw = styles[key]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc_val = roc_auc_score(y_test, prob)
        ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={auc_val:.3f})")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10.5, fontweight="bold")
    ax_roc.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=10.5, fontweight="bold")
    ax_roc.set_title(
        f"A · Held-Out ROC Curves (Day-30 Active Cohort, N={len(y_test):,})",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax_roc.legend(loc="lower right", fontsize=8.8, framealpha=0.93)
    ax_roc.grid(True)

    # Panel B: Precision-Recall Curves
    ax_pr = axes[0, 1]
    prevalence = float(np.mean(y_test))
    ax_pr.axhline(prevalence, color="#bbbbbb", linestyle=":", linewidth=1.2, label=f"Base Prevalence ({prevalence:.3f})")
    for key, prob in model_probs.items():
        label, color, ls, lw = styles[key]
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap_val = average_precision_score(y_test, prob)
        ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label} (PR-AUC={ap_val:.3f})")
    ax_pr.set_xlabel("Recall (At-Risk Students Caught)", fontsize=10.5, fontweight="bold")
    ax_pr.set_ylabel("Precision (Flagged Students Truly At-Risk)", fontsize=10.5, fontweight="bold")
    ax_pr.set_title(
        "B · Precision–Recall Curves (Early Intervention Targeting)",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax_pr.set_ylim(0.35, 1.02)
    ax_pr.legend(loc="lower left", fontsize=8.8, framealpha=0.93)
    ax_pr.grid(True)

    # Panel C: Calibration (Reliability) Curves
    ax_cal = axes[1, 0]
    ax_cal.plot([0, 1], [0, 1], color="#333333", linestyle=":", linewidth=1.3, label="Perfect Calibration")
    for key in ["M1_Demographic_Baseline", "M2_Day30_Ridge_L2", "M5_Day30_RandomForest", "M6_Day30_LightGBM", "M7_Day30_XGBoost"]:
        prob = model_probs[key]
        label, color, ls, lw = styles[key]
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_test, prob)
        ece = expected_calibration_error(y_test, prob)
        ax_cal.plot(
            mean_pred, frac_pos, marker="o", markersize=4.5,
            color=color, linestyle=ls, linewidth=lw * 0.9,
            label=f"{label} (Brier={brier:.3f}, ECE={ece:.3f})",
        )
    ax_cal.set_xlabel("Mean Predicted At-Risk Probability", fontsize=10.5, fontweight="bold")
    ax_cal.set_ylabel("Observed Fraction of At-Risk Students", fontsize=10.5, fontweight="bold")
    ax_cal.set_title(
        "C · Probability Calibration (Reliability Curves)",
        fontsize=12, fontweight="bold", pad=10,
    )
    ax_cal.legend(loc="upper left", fontsize=8.3, framealpha=0.93)
    ax_cal.grid(True)

    # Panel D: Best Model Confusion Matrix (at F1-optimal threshold) + Operating Points Summary
    ax_cm = axes[1, 1]
    best_prob = model_probs[best_model_name]
    t_f1 = best_metrics["cv_opt_threshold_f1"]
    t_f2 = best_metrics["cv_opt_threshold_f2"]
    cm = confusion_matrix(y_test, (best_prob >= t_f1).astype(int))
    cm_pct = cm / cm.sum() * 100.0

    im = ax_cm.imshow(cm, cmap="Blues", aspect="auto")
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = cm_pct[i, j]
            text_color = "white" if val > cm.max() * 0.55 else "#1a1a1a"
            ax_cm.text(
                j, i, f"{val:,}\n({pct:.1f}%)",
                ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=text_color,
            )

    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Predicted Pass (0)", "Predicted At-Risk (1)"], fontsize=10, fontweight="bold")
    ax_cm.set_yticklabels(["Actual Pass (0)", "Actual At-Risk (1)"], fontsize=10, fontweight="bold")
    ax_cm.set_title(
        f"D · Best Model Confusion Matrix: {best_model_name}\n(F1-Optimal Threshold τ = {t_f1:.2f})",
        fontsize=11.8, fontweight="bold", pad=10,
    )
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    summary_box = (
        f"Operating Points (Test N={len(y_test):,}):\n"
        f"• Default (τ=0.50): Acc={best_metrics['test_accuracy_05']:.3f}, "
        f"Prec={best_metrics['test_precision_05']:.3f}, Rec={best_metrics['test_recall_05']:.3f}, F1={best_metrics['test_f1_05']:.3f}\n"
        f"• F1-Opt  (τ={t_f1:.2f}): Prec={best_metrics['test_precision_f1_opt']:.3f}, "
        f"Rec={best_metrics['test_recall_f1_opt']:.3f}, FPR={best_metrics['test_fpr_f1_opt']:.3f}, F1={best_metrics['test_f1_opt']:.3f}\n"
        f"• F2-Opt  (τ={t_f2:.2f}): Prec={best_metrics['test_precision_f2_opt']:.3f}, "
        f"Rec={best_metrics['test_recall_f2_opt']:.3f}, FPR={best_metrics['test_fpr_f2_opt']:.3f}, F2={best_metrics['test_f2_opt']:.3f}"
    )
    ax_cm.text(
        0.5, -0.26, summary_box,
        transform=ax_cm.transAxes,
        ha="center", va="top", fontsize=8.5,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8f9fa", edgecolor="#cccccc"),
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------
# Build Unified Comparison Table (Part 1 + Part 2)
# ------------------------------------------------------------------
def save_unified_comparison_table(gbdt_df: pd.DataFrame) -> Path:
    baseline_path = OUTPUTS_DIR / "baseline_metrics.csv"
    out_path = OUTPUTS_DIR / "model_comparison_table.csv"

    common_cols = [
        "cohort",
        "model_family",
        "model",
        "n_train",
        "n_test",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "cv_pr_auc_mean",
        "cv_pr_auc_std",
        "cv_brier_mean",
        "cv_brier_std",
        "test_roc_auc",
        "test_roc_auc_ci_low",
        "test_roc_auc_ci_high",
        "test_pr_auc",
        "test_brier_score",
        "test_log_loss",
        "test_accuracy_05",
        "test_f1_05",
        "cv_opt_threshold_f1",
        "test_f1_opt",
    ]

    frames = []
    if baseline_path.exists():
        b_df = pd.read_csv(baseline_path)
        b_df["model_family"] = "Linear_Econometric"
        frames.append(b_df[common_cols])
    frames.append(gbdt_df[common_cols])

    merged = pd.concat(frames, ignore_index=True)
    cohort_order = {"day30_active": 0, "all": 1}
    merged["_c_ord"] = merged["cohort"].map(cohort_order)
    merged = merged.sort_values(
        by=["_c_ord", "test_roc_auc"], ascending=[True, False]
    ).drop(columns=["_c_ord"])
    merged.to_csv(out_path, index=False)
    return out_path


# ------------------------------------------------------------------
# Main Execution Pipeline
# ------------------------------------------------------------------
def run_all_gbdt_models() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assert_no_leakage(DAY30_ALL_FEATURES)

    all_metrics = []
    all_hyperparams = {}

    for cohort in ["day30_active", "all"]:
        print(f"\n{'=' * 76}")
        print(f"Running Tree Ensemble & GBDT Pipeline (Optuna 5-Fold CV) — Cohort: {cohort}")
        print(f"{'=' * 76}")
        train_df, test_df = load_master_with_splits(cohort)
        y_test = test_df[TARGET_COL].to_numpy()

        # Precompute GBDT fold matrices once per cohort (shared by LightGBM & XGBoost)
        gbdt_fold_cache = build_fold_cache(train_df, build_gbdt_preprocessor)

        print("  [1/3] Training Random Forest (5-fold CV grid)...")
        rf_res = train_random_forest(cohort, train_df, test_df)
        all_metrics.append(rf_res["metrics"])
        all_hyperparams[f"{cohort}__M5_Day30_RandomForest"] = rf_res["best_params"]

        print(f"  [2/3] Tuning LightGBM ({N_TRIALS_LGBM} Optuna trials x 5 folds)...")
        lgb_res = train_lightgbm(cohort, train_df, test_df, gbdt_fold_cache, N_TRIALS_LGBM)
        all_metrics.append(lgb_res["metrics"])
        all_hyperparams[f"{cohort}__M6_Day30_LightGBM"] = lgb_res["best_params"]

        print(f"  [3/3] Tuning XGBoost  ({N_TRIALS_XGB} Optuna trials x 5 folds)...")
        xgb_res = train_xgboost(cohort, train_df, test_df, gbdt_fold_cache, N_TRIALS_XGB)
        all_metrics.append(xgb_res["metrics"])
        all_hyperparams[f"{cohort}__M7_Day30_XGBoost"] = xgb_res["best_params"]

        cohort_results = {
            "M5_Day30_RandomForest": rf_res,
            "M6_Day30_LightGBM": lgb_res,
            "M7_Day30_XGBoost": xgb_res,
        }

        print(f"\n  Summary — Cohort: {cohort}")
        for name, res in cohort_results.items():
            m = res["metrics"]
            print(
                f"    {name:24s} | CV AUC={m['cv_roc_auc_mean']:.4f}±{m['cv_roc_auc_std']:.4f} | "
                f"Test AUC={m['test_roc_auc']:.4f} [{m['test_roc_auc_ci_low']:.4f}, {m['test_roc_auc_ci_high']:.4f}] | "
                f"PR-AUC={m['test_pr_auc']:.4f} | Brier={m['test_brier_score']:.4f} | "
                f"F1@opt({m['cv_opt_threshold_f1']:.2f})={m['test_f1_opt']:.4f} | "
                f"F2@opt({m['cv_opt_threshold_f2']:.2f})={m['test_f2_opt']:.4f} | "
                f"time={m['train_time_sec']}s"
            )

        # Select winning single GBDT model strictly by 5-fold CV ROC-AUC (zero test leakage!)
        gbdt_candidates = [("M6_Day30_LightGBM", lgb_res), ("M7_Day30_XGBoost", xgb_res)]
        best_name, best_res = max(
            gbdt_candidates, key=lambda kv: kv[1]["metrics"]["cv_roc_auc_mean"]
        )
        bm = best_res["metrics"]
        print(
            f"\n  >>> Winner on {cohort} (by CV ROC-AUC): {best_name} "
            f"(CV AUC={bm['cv_roc_auc_mean']:.4f}, Test AUC={bm['test_roc_auc']:.4f})"
        )

        # Export held-out test predictions with demographic columns for Part 3 Fairness Audit
        meta_cols = KEY_COLS + [
            "gender",
            "region",
            "highest_education",
            "imd_band",
            "age_band",
            "disability",
            "final_result",
            TARGET_COL,
        ]
        preds_df = test_df[meta_cols].copy()
        preds_df["cohort"] = cohort
        preds_df["best_model"] = best_name
        preds_df["prob_rf"] = rf_res["test_prob"]
        preds_df["prob_lgbm"] = lgb_res["test_prob"]
        preds_df["prob_xgb"] = xgb_res["test_prob"]
        preds_df["prob_best"] = best_res["test_prob"]
        preds_df["pred_05"] = (best_res["test_prob"] >= 0.50).astype(int)
        preds_df["pred_f1_opt"] = (
            best_res["test_prob"] >= bm["cv_opt_threshold_f1"]
        ).astype(int)
        preds_df["pred_f2_opt"] = (
            best_res["test_prob"] >= bm["cv_opt_threshold_f2"]
        ).astype(int)

        if cohort == "day30_active":
            preds_path = OUTPUTS_DIR / "test_predictions.csv"
            preds_df.to_csv(preds_path, index=False)

            # Save standardized model bundle for Part 3 TreeSHAP & Fairness
            for bundle_path in [SHAP_BUNDLE_PATH, BEST_MODEL_PATH]:
                save_model_bundle(
                    pipeline=best_res["pipeline"],
                    preprocessor=best_res["preprocessor"],
                    estimator=best_res["estimator"],
                    feature_names=best_res["feature_names"],
                    raw_feature_cols=DAY30_ALL_FEATURES,
                    threshold=bm["cv_opt_threshold_f1"],
                    cohort=cohort,
                    model_name=best_name,
                    metrics=bm,
                    path=bundle_path,
                )

            # Generate 2x2 ROC / PR / Calibration / Confusion Matrix figure
            ref_probs = get_baseline_reference_probs(train_df, test_df)
            plot_probs = {
                "M1_Demographic_Baseline": ref_probs["M1_Demographic_Baseline"],
                "M2_Day30_Ridge_L2": ref_probs["M2_Day30_Ridge_L2"],
                "M5_Day30_RandomForest": rf_res["test_prob"],
                "M6_Day30_LightGBM": lgb_res["test_prob"],
                "M7_Day30_XGBoost": xgb_res["test_prob"],
            }
            fig_path = OUTPUTS_DIR / "roc_pr_calibration.png"
            plot_diagnostics(y_test, plot_probs, best_name, bm, fig_path)
            print(f"  Saved primary predictions : {preds_path}")
            print(f"  Saved SHAP model bundle   : {SHAP_BUNDLE_PATH}")
            print(f"  Saved best model bundle   : {BEST_MODEL_PATH}")
            print(f"  Saved diagnostic figure   : {fig_path}")
        else:
            all_preds_path = OUTPUTS_DIR / "test_predictions_all_cohort.csv"
            preds_df.to_csv(all_preds_path, index=False)
            print(f"  Saved full-cohort preds   : {all_preds_path}")

    gbdt_df = pd.DataFrame(all_metrics)
    gbdt_metrics_path = OUTPUTS_DIR / "gbdt_metrics.csv"
    gbdt_df.to_csv(gbdt_metrics_path, index=False)

    comp_path = save_unified_comparison_table(gbdt_df)

    hp_path = OUTPUTS_DIR / "best_hyperparams.json"
    with open(hp_path, "w", encoding="utf-8") as f:
        json.dump(all_hyperparams, f, indent=2)

    print(f"\n{'=' * 76}")
    print(f"Saved GBDT metrics        : {gbdt_metrics_path}")
    print(f"Saved unified comparison  : {comp_path}")
    print(f"Saved best hyperparams    : {hp_path}")
    print("Stage 3 Part 2 completed successfully.")
    print(f"{'=' * 76}")


if __name__ == "__main__":
    run_all_gbdt_models()
