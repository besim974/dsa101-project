"""
Stage 3 · Part 1: Regularized Econometric & Baseline Models (M. Mansur Güney)
DSA 101 Introduction to Data Science · Team Fun_Society

Trains and evaluates strictly zero-leakage Day-30 linear & econometric models using
the shared student-grouped splits (outputs/splits.csv, random_state=42):
  1. M1_Demographic_Baseline      : Static demographic traits only (apples-to-apples baseline)
  2. M2_Day30_Ridge_L2            : L2-regularized Logistic Regression on all Day-30 features
  3. M3_Day30_Lasso_L1            : L1-regularized Logistic Regression (feature selection / sparsity)
  4. M4_Day30_Ridge_Interactions  : L2 Logistic Regression + socioeconomic & behavioral interactions
  5. Statsmodels Econometric Logit: Exact Odds Ratios, 95% CIs, p-values, and LR interaction test

Evaluated on BOTH cohorts:
  - day30_active (primary operational cohort: students still enrolled at Day 30, N = 27,466)
  - all          (full OULAD cohort, N = 32,593, for direct comparison with Stage 2 Checkpoint)

Outputs:
  - outputs/baseline_metrics.csv
  - outputs/econometric_coefficients.csv
  - outputs/baseline_roc_and_odds.png
"""

from __future__ import annotations

import inspect
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    COURSE_CONTEXT_CAT_COLS,
    COURSE_CONTEXT_NUM_COLS,
    DAY30_ALL_CAT_COLS,
    DAY30_ALL_FEATURES,
    DAY30_ALL_NUM_COLS,
    DEMOGRAPHIC_CAT_COLS,
    DEMOGRAPHIC_FEATURES,
    DEMOGRAPHIC_NUM_COLS,
    N_CV_FOLDS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    assert_no_leakage,
    load_master_with_splits,
)

# Right-skewed click/intensity columns that benefit from log1p scaling in linear models
SKEWED_CLICK_COLS = [
    "clicks_pre_course",
    "clicks_first_30d",
    "clicks_days_0_14",
    "clicks_days_15_30",
    "clicks_forum_30d",
    "clicks_content_30d",
    "clicks_quiz_30d",
    "clicks_homepage_30d",
    "clicks_url_30d",
    "clicks_per_active_day_30d",
]

IMD_TO_ORDINAL = {
    "0-10%": 0.0,
    "10-20%": 1.0,
    "20-30%": 2.0,
    "30-40%": 3.0,
    "40-50%": 4.0,
    "50-60%": 5.0,
    "60-70%": 6.0,
    "70-80%": 7.0,
    "80-90%": 8.0,
    "90-100%": 9.0,
}

LOW_EDU_SET = {"No Formal quals", "Lower Than A Level"}


def make_logistic_regression(
    C: float,
    l1_ratio: float = 0.0,
    max_iter: int = 2000,
) -> LogisticRegression:
    """Version-safe LogisticRegression factory (handles sklearn >= 1.10 alpha/l1_ratio and < 1.8 penalty/C)."""
    params = inspect.signature(LogisticRegression.__init__).parameters

    if "alpha" in params:
        # scikit-learn >= 1.10: alpha = 1 / C, use newton-cd-gram for L1 (100x faster, zero warnings)
        solver = "newton-cd-gram" if l1_ratio > 0 else "lbfgs"
        return LogisticRegression(
            alpha=1.0 / float(C),
            l1_ratio=float(l1_ratio),
            solver=solver,
            max_iter=max_iter,
            random_state=RANDOM_STATE,
        )
    solver = "liblinear" if l1_ratio > 0 else "lbfgs"
    penalty = "l1" if l1_ratio >= 0.5 else "l2"
    return LogisticRegression(
        C=float(C),
        penalty=penalty,
        solver=solver,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
    )


class SocioeconomicInteractionTransformer(BaseEstimator, TransformerMixin):
    """
    Leakage-free fold-fitted builder for centered socioeconomic & behavioral interaction terms:
      1. imd_x_clicks_30d         : IMD affluence index x log1p(clicks_first_30d)
      2. imd_x_active_days_30d    : IMD affluence index x active_days_30d
      3. imd_x_has_submission_30d : IMD affluence index x has_30d_submission
      4. low_edu_x_clicks_30d     : Low prior education x log1p(clicks_first_30d)
      5. forum_x_content_30d      : log1p(clicks_forum_30d) x log1p(clicks_content_30d)
    """

    FEATURE_NAMES = [
        "imd_ordinal",
        "imd_is_unknown",
        "low_education_flag",
        "imd_x_clicks_30d",
        "imd_x_active_days_30d",
        "imd_x_has_submission_30d",
        "low_edu_x_clicks_30d",
        "forum_x_content_30d",
    ]

    def _extract_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        imd_raw = X["imd_band"].map(IMD_TO_ORDINAL)
        imd_unknown = imd_raw.isna().astype(float).to_numpy()
        imd_num = imd_raw.fillna(4.5).to_numpy(dtype=float)

        low_edu = X["highest_education"].isin(LOW_EDU_SET).astype(float).to_numpy()
        log_clicks = np.log1p(np.clip(X["clicks_first_30d"].fillna(0).to_numpy(dtype=float), 0, None))
        active_days = X["active_days_30d"].fillna(0).to_numpy(dtype=float)
        has_sub = X["has_30d_submission"].fillna(0).to_numpy(dtype=float)
        log_forum = np.log1p(np.clip(X["clicks_forum_30d"].fillna(0).to_numpy(dtype=float), 0, None))
        log_content = np.log1p(np.clip(X["clicks_content_30d"].fillna(0).to_numpy(dtype=float), 0, None))
        return {
            "imd": imd_num,
            "imd_unknown": imd_unknown,
            "low_edu": low_edu,
            "log_clicks": log_clicks,
            "active_days": active_days,
            "has_sub": has_sub,
            "log_forum": log_forum,
            "log_content": log_content,
        }

    def fit(self, X: pd.DataFrame, y=None):
        c = self._extract_components(X)
        self.means_ = {
            k: float(np.mean(v))
            for k, v in c.items()
            if k in {"imd", "log_clicks", "active_days", "log_forum", "log_content"}
        }
        self.stds_ = {
            k: float(np.std(v)) or 1.0
            for k, v in c.items()
            if k in {"imd", "log_clicks", "active_days", "log_forum", "log_content"}
        }
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        c = self._extract_components(X)
        z_imd = (c["imd"] - self.means_["imd"]) / self.stds_["imd"]
        z_clicks = (c["log_clicks"] - self.means_["log_clicks"]) / self.stds_["log_clicks"]
        z_days = (c["active_days"] - self.means_["active_days"]) / self.stds_["active_days"]
        z_forum = (c["log_forum"] - self.means_["log_forum"]) / self.stds_["log_forum"]
        z_content = (c["log_content"] - self.means_["log_content"]) / self.stds_["log_content"]

        return np.column_stack(
            [
                z_imd,
                c["imd_unknown"],
                c["low_edu"],
                z_imd * z_clicks,
                z_imd * z_days,
                z_imd * c["has_sub"],
                c["low_edu"] * z_clicks,
                z_forum * z_content,
            ]
        )

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array(self.FEATURE_NAMES, dtype=object)


def _log1p_safe(arr: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(arr, 0.0, None))


def build_preprocessor(
    cat_cols: list[str],
    num_cols: list[str],
    include_interactions: bool = False,
) -> ColumnTransformer:
    skewed_cols = [c for c in num_cols if c in SKEWED_CLICK_COLS]
    plain_num_cols = [c for c in num_cols if c not in SKEWED_CLICK_COLS]

    transformers = []
    if skewed_cols:
        skewed_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(_log1p_safe, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("skew_num", skewed_pipe, skewed_cols))

    if plain_num_cols:
        plain_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", plain_pipe, plain_num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if include_interactions:
        inter_cols = [
            "imd_band",
            "highest_education",
            "clicks_first_30d",
            "active_days_30d",
            "has_30d_submission",
            "clicks_forum_30d",
            "clicks_content_30d",
        ]
        inter_pipe = Pipeline(
            [
                ("inter", SocioeconomicInteractionTransformer()),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("interactions", inter_pipe, inter_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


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


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    thresholds = np.linspace(0.15, 0.85, 71)
    best_t, best_f1 = 0.50, -1.0
    for t in thresholds:
        score = f1_score(y_true, (y_prob >= t).astype(int))
        if score > best_f1:
            best_f1 = score
            best_t = float(t)
    return best_t


def evaluate_model_with_cv(
    model_name: str,
    cohort: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    l1_ratio: float,
    c_grid: list[float],
    include_interactions: bool = False,
) -> tuple[dict, Pipeline, np.ndarray, np.ndarray]:
    feature_cols = cat_cols + num_cols
    assert_no_leakage(feature_cols)

    X_train = train_df[feature_cols]
    y_train = train_df[TARGET_COL].to_numpy()
    folds = train_df["cv_fold"].to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COL].to_numpy()

    # Pre-fit preprocessor strictly ONCE per training fold (zero leakage, avoids redundant work across C grid)
    fold_cache = []
    for fold_id in range(N_CV_FOLDS):
        tr_mask = folds != fold_id
        va_mask = folds == fold_id
        pre = build_preprocessor(cat_cols, num_cols, include_interactions)
        X_tr_f = pre.fit_transform(X_train.iloc[tr_mask], y_train[tr_mask])
        X_va_f = pre.transform(X_train.iloc[va_mask])
        fold_cache.append((tr_mask, va_mask, X_tr_f, y_train[tr_mask], X_va_f, y_train[va_mask]))

    best_c = c_grid[0]
    best_cv_auc = -1.0
    best_cv_stats = {}
    best_oof = np.zeros(len(train_df), dtype=float)

    for c_val in c_grid:
        fold_aucs, fold_prs, fold_briers = [], [], []
        oof_preds = np.zeros(len(train_df), dtype=float)

        for _, va_mask, X_tr_f, y_tr_f, X_va_f, y_va_f in fold_cache:
            clf = make_logistic_regression(C=c_val, l1_ratio=l1_ratio)
            clf.fit(X_tr_f, y_tr_f)
            va_prob = clf.predict_proba(X_va_f)[:, 1]
            oof_preds[va_mask] = va_prob

            fold_aucs.append(roc_auc_score(y_va_f, va_prob))
            fold_prs.append(average_precision_score(y_va_f, va_prob))
            fold_briers.append(brier_score_loss(y_va_f, va_prob))

        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_cv_auc:
            best_cv_auc = mean_auc
            best_c = c_val
            best_oof = oof_preds
            best_cv_stats = {
                "cv_roc_auc_mean": mean_auc,
                "cv_roc_auc_std": float(np.std(fold_aucs)),
                "cv_pr_auc_mean": float(np.mean(fold_prs)),
                "cv_pr_auc_std": float(np.std(fold_prs)),
                "cv_brier_mean": float(np.mean(fold_briers)),
                "cv_brier_std": float(np.std(fold_briers)),
            }

    # Refit best C on full training set & evaluate on strictly held-out test set
    final_pipe = Pipeline(
        [
            ("pre", build_preprocessor(cat_cols, num_cols, include_interactions)),
            ("clf", make_logistic_regression(C=best_c, l1_ratio=l1_ratio)),
        ]
    )
    final_pipe.fit(X_train, y_train)
    test_prob = final_pipe.predict_proba(X_test)[:, 1]

    ci_low, ci_high = bootstrap_auc_ci(y_test, test_prob)
    opt_thresh = find_optimal_f1_threshold(y_train, best_oof)

    coefs = final_pipe.named_steps["clf"].coef_.ravel()
    n_nonzero = int(np.sum(np.abs(coefs) > 1e-6))

    metrics = {
        "cohort": cohort,
        "model": model_name,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "best_C": best_c,
        "l1_ratio": l1_ratio,
        **best_cv_stats,
        "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
        "test_roc_auc_ci_low": ci_low,
        "test_roc_auc_ci_high": ci_high,
        "test_pr_auc": float(average_precision_score(y_test, test_prob)),
        "test_brier_score": float(brier_score_loss(y_test, test_prob)),
        "test_log_loss": float(log_loss(y_test, test_prob)),
        "test_accuracy_05": float(accuracy_score(y_test, (test_prob >= 0.5).astype(int))),
        "test_f1_05": float(f1_score(y_test, (test_prob >= 0.5).astype(int))),
        "cv_opt_threshold_f1": opt_thresh,
        "test_f1_opt": float(f1_score(y_test, (test_prob >= opt_thresh).astype(int))),
        "n_nonzero_coefs": n_nonzero,
        "n_total_coefs": int(len(coefs)),
    }
    return metrics, final_pipe, test_prob, best_oof


def fit_statsmodels_econometric_logit(
    train_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """
    Fit a full-rank, interpretable econometric Logit model via statsmodels (MLE) on the
    primary day30_active training set to obtain exact standard errors, z-stats, p-values,
    Odds Ratios (95% CI), and a formal Likelihood-Ratio test for interaction terms.
    """
    df = train_df.copy()

    # Orthogonal behavioral predictors: total volume + activity composition shares (avoids VIF collinearity)
    total_30d_safe = df["clicks_first_30d"].clip(lower=0) + 1.0
    design = pd.DataFrame(index=df.index)
    design["log_clicks_first_30d"] = np.log1p(df["clicks_first_30d"].clip(lower=0))
    design["log_clicks_pre_course"] = np.log1p(df["clicks_pre_course"].clip(lower=0))
    design["content_share_30d"] = df["clicks_content_30d"].clip(lower=0) / total_30d_safe
    design["quiz_share_30d"] = df["clicks_quiz_30d"].clip(lower=0) / total_30d_safe
    design["forum_share_30d"] = df["clicks_forum_30d"].clip(lower=0) / total_30d_safe
    design["active_days_30d"] = df["active_days_30d"].astype(float)
    design["last_active_day_30d"] = df["last_active_day_30d"].fillna(
        df["last_active_day_30d"].median()
    )
    design["click_trend_ratio_30d"] = np.log1p(df["click_trend_ratio_30d"].clip(lower=0))
    design["has_30d_submission"] = df["has_30d_submission"].astype(float)
    design["first_30d_avg_score"] = df["first_30d_avg_score"].fillna(
        df["first_30d_avg_score"].median()
    )
    design["first_30d_submission_delay"] = df["first_30d_submission_delay"].fillna(0.0)
    design["days_before_start_registered"] = df["days_before_start_registered"].fillna(
        df["days_before_start_registered"].median()
    )

    # Demographic controls
    design["imd_affluence_ordinal"] = df["imd_band"].map(IMD_TO_ORDINAL).fillna(4.5)
    design["imd_is_unknown"] = (df["imd_band"] == "Unknown").astype(float)
    design["low_education_flag"] = df["highest_education"].isin(LOW_EDU_SET).astype(float)
    design["num_of_prev_attempts"] = df["num_of_prev_attempts"].astype(float)
    design["studied_credits"] = df["studied_credits"].astype(float)
    design["is_male"] = (df["gender"] == "M").astype(float)
    design["has_disability"] = (df["disability"] == "Y").astype(float)
    design["age_35_55"] = (df["age_band"] == "35-55").astype(float)
    design["age_55_plus"] = (df["age_band"] == "55<=").astype(float)

    # Standardize continuous predictors for comparable 1-SD Odds Ratios
    continuous_cols = [
        "log_clicks_first_30d",
        "log_clicks_pre_course",
        "content_share_30d",
        "quiz_share_30d",
        "forum_share_30d",
        "active_days_30d",
        "last_active_day_30d",
        "click_trend_ratio_30d",
        "first_30d_avg_score",
        "first_30d_submission_delay",
        "days_before_start_registered",
        "imd_affluence_ordinal",
        "num_of_prev_attempts",
        "studied_credits",
    ]
    for col in continuous_cols:
        std = design[col].std()
        design[col] = (design[col] - design[col].mean()) / (std if std > 0 else 1.0)

    # Module fixed effects (reference = AAA)
    mod_dummies = pd.get_dummies(df["code_module"], prefix="mod", drop_first=True, dtype=float)
    X_main = pd.concat([design, mod_dummies], axis=1)

    # Explicit socioeconomic & behavioral interaction terms (on standardized main effects)
    interactions = pd.DataFrame(index=df.index)
    interactions["imd_x_clicks_30d"] = (
        design["imd_affluence_ordinal"] * design["log_clicks_first_30d"]
    )
    interactions["imd_x_active_days_30d"] = (
        design["imd_affluence_ordinal"] * design["active_days_30d"]
    )
    interactions["imd_x_has_submission_30d"] = (
        design["imd_affluence_ordinal"] * design["has_30d_submission"]
    )
    interactions["low_edu_x_clicks_30d"] = (
        design["low_education_flag"] * design["log_clicks_first_30d"]
    )
    interactions["forum_x_content_share_30d"] = (
        design["forum_share_30d"] * design["content_share_30d"]
    )
    X_full = pd.concat([X_main, interactions], axis=1)

    y = df[TARGET_COL].astype(float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_main = sm.Logit(y, sm.add_constant(X_main)).fit(disp=False, maxiter=200)
        res_full = sm.Logit(y, sm.add_constant(X_full)).fit(disp=False, maxiter=200)

    # Formal Likelihood-Ratio test for joint significance of interaction terms
    lr_stat = float(2.0 * (res_full.llf - res_main.llf))
    lr_df = int(X_full.shape[1] - X_main.shape[1])
    lr_pval = float(chi2.sf(lr_stat, lr_df))

    conf = res_full.conf_int()
    econ_table = pd.DataFrame(
        {
            "source": "statsmodels_logit_interactions",
            "feature": res_full.params.index,
            "coef": res_full.params.values,
            "std_err": res_full.bse.values,
            "z_stat": res_full.tvalues.values,
            "p_value": res_full.pvalues.values,
            "odds_ratio": np.exp(res_full.params.values),
            "or_ci_low_95": np.exp(conf[0].values),
            "or_ci_high_95": np.exp(conf[1].values),
        }
    )

    lr_summary = {
        "lr_stat": lr_stat,
        "lr_df": lr_df,
        "lr_p_value": lr_pval,
        "pseudo_r2_main": float(res_main.prsquared),
        "pseudo_r2_full": float(res_full.prsquared),
    }
    return econ_table, lr_summary


def extract_sklearn_coefs(pipe: Pipeline, source_label: str) -> pd.DataFrame:
    feature_names = pipe.named_steps["pre"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_.ravel()
    return pd.DataFrame(
        {
            "source": source_label,
            "feature": feature_names,
            "coef": coefs,
            "std_err": np.nan,
            "z_stat": np.nan,
            "p_value": np.nan,
            "odds_ratio": np.exp(coefs),
            "or_ci_low_95": np.nan,
            "or_ci_high_95": np.nan,
        }
    )


def plot_roc_and_odds(
    y_test: np.ndarray,
    roc_data: dict[str, tuple[np.ndarray, dict]],
    econ_table: pd.DataFrame,
    out_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), dpi=300)

    # --------------------------------------------------------------
    # Panel A: Held-Out Test ROC Curves (Day-30 Active Cohort)
    # --------------------------------------------------------------
    ax1 = axes[0]
    styles = {
        "M1_Demographic_Baseline": ("#64748b", "--", 2.0, "Demographic Baseline"),
        "M2_Day30_Ridge_L2": ("#2563eb", "-", 2.5, "Day-30 Ridge (L2)"),
        "M3_Day30_Lasso_L1": ("#059669", "-.", 2.2, "Day-30 Lasso (L1)"),
        "M4_Day30_Ridge_Interactions": ("#dc2626", "-", 2.3, "Day-30 Ridge + Interactions"),
    }

    base_auc = roc_data["M1_Demographic_Baseline"][1]["test_roc_auc"]
    best_auc = max(m["test_roc_auc"] for _, m in roc_data.values())

    for key, (probs, m) in roc_data.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        color, ls, lw, label = styles[key]
        ax1.plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            linewidth=lw,
            label=(
                f"{label}: AUC={m['test_roc_auc']:.3f} "
                f"[{m['test_roc_auc_ci_low']:.3f}, {m['test_roc_auc_ci_high']:.3f}]"
            ),
        )

    ax1.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=1.2, label="Random Chance (0.500)")
    ax1.annotate(
        f"+{(best_auc - base_auc)*100:.1f} AUC pts gain\nover demographics\n(Day-30 Active, N={len(y_test):,})",
        xy=(0.45, 0.30),
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax1.set_xlabel("False Positive Rate (Flagging Passing Students)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Catching At-Risk Students)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "A · Held-Out Test ROC Benchmark\n(Student-Grouped Split, Zero Data Leakage)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    ax1.grid(True)

    # --------------------------------------------------------------
    # Panel B: Econometric Odds Ratios Forest Plot (1-SD Effect Sizes)
    # --------------------------------------------------------------
    ax2 = axes[1]
    selected_features = [
        ("has_30d_submission", "Submitted Assessment by Day 30 (Binary)"),
        ("first_30d_avg_score", "Day-30 Avg Assessment Score (+1 SD)"),
        ("active_days_30d", "Active Study Days in First 30d (+1 SD)"),
        ("log_clicks_first_30d", "Day-30 Total Clicks, log1p (+1 SD)"),
        ("last_active_day_30d", "Last Active Day in First 30d (+1 SD)"),
        ("log_clicks_pre_course", "Pre-Course Clicks, log1p (+1 SD)"),
        ("content_share_30d", "Content Click Share in First 30d (+1 SD)"),
        ("quiz_share_30d", "Quiz Click Share in First 30d (+1 SD)"),
        ("forum_share_30d", "Forum Click Share in First 30d (+1 SD)"),
        ("first_30d_submission_delay", "Day-30 Submission Delay (+1 SD)"),
        ("imd_affluence_ordinal", "IMD Affluence Decile (+1 SD)"),
        ("low_education_flag", "Low Prior Education (Binary)"),
        ("imd_x_clicks_30d", "Interaction: IMD × Day-30 Clicks"),
        ("low_edu_x_clicks_30d", "Interaction: Low Edu × Day-30 Clicks"),
        ("forum_x_content_share_30d", "Interaction: Forum × Content Share"),
    ]

    sub = econ_table.set_index("feature")
    plot_rows = []
    for feat, pretty in selected_features:
        if feat in sub.index:
            r = sub.loc[feat]
            stars = "***" if r["p_value"] < 0.001 else ("**" if r["p_value"] < 0.01 else ("*" if r["p_value"] < 0.05 else "ns"))
            plot_rows.append((pretty, r["odds_ratio"], r["or_ci_low_95"], r["or_ci_high_95"], stars))

    plot_rows = plot_rows[::-1]  # Top-to-bottom order
    y_pos = np.arange(len(plot_rows))

    ax2.axvline(1.0, color="#334155", linestyle="--", linewidth=1.2, zorder=1)
    for idx, (label, or_val, lo, hi, stars) in enumerate(plot_rows):
        color = "#059669" if or_val < 1.0 else "#dc2626"
        if stars == "ns":
            color = "#64748b"
        ax2.errorbar(
            or_val,
            idx,
            xerr=[[or_val - lo], [hi - or_val]],
            fmt="o",
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=3,
            markersize=6,
            zorder=3,
        )
        ax2.text(
            hi + 0.025,
            idx,
            f"OR={or_val:.2f} ({stars})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1e293b",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in plot_rows], fontsize=8.8)
    ax2.set_xlabel("Odds Ratio for Academic Risk (OR < 1 = Protective, OR > 1 = Higher Risk)", fontsize=10, fontweight="bold")
    ax2.set_title(
        "B · Econometric Logit Odds Ratios (95% CI)\n(Day-30 Behavioral Predictors & Socioeconomic Interactions)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    max_hi = max(r[3] for r in plot_rows)
    ax2.set_xlim(0.15, max_hi + 0.45)
    ax2.grid(axis="x", zorder=0)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_all_baselines() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    assert_no_leakage(DEMOGRAPHIC_FEATURES)
    assert_no_leakage(DAY30_ALL_FEATURES)

    all_metrics = []
    primary_roc_data = {}
    primary_y_test = None
    coef_frames = []

    ridge_c_grid = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    lasso_c_grid = [0.005, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

    for cohort in ["day30_active", "all"]:
        print(f"\n{'=' * 72}")
        print(f"Running Econometric & Regularized Baselines — Cohort: {cohort}")
        print(f"{'=' * 72}")
        train_df, test_df = load_master_with_splits(cohort)

        model_specs = [
            (
                "M1_Demographic_Baseline",
                DEMOGRAPHIC_CAT_COLS,
                DEMOGRAPHIC_NUM_COLS,
                0.0,
                [10.0],
                False,
            ),
            (
                "M2_Day30_Ridge_L2",
                DAY30_ALL_CAT_COLS,
                DAY30_ALL_NUM_COLS,
                0.0,
                ridge_c_grid,
                False,
            ),
            (
                "M3_Day30_Lasso_L1",
                DAY30_ALL_CAT_COLS,
                DAY30_ALL_NUM_COLS,
                1.0,
                lasso_c_grid,
                False,
            ),
            (
                "M4_Day30_Ridge_Interactions",
                DAY30_ALL_CAT_COLS,
                DAY30_ALL_NUM_COLS,
                0.0,
                ridge_c_grid,
                True,
            ),
        ]

        for name, c_cols, n_cols, l1_r, grid, use_inter in model_specs:
            metrics, pipe, test_prob, _ = evaluate_model_with_cv(
                model_name=name,
                cohort=cohort,
                train_df=train_df,
                test_df=test_df,
                cat_cols=c_cols,
                num_cols=n_cols,
                l1_ratio=l1_r,
                c_grid=grid,
                include_interactions=use_inter,
            )
            all_metrics.append(metrics)
            print(
                f"  {name:28s} | CV AUC={metrics['cv_roc_auc_mean']:.4f}±{metrics['cv_roc_auc_std']:.4f} | "
                f"Test AUC={metrics['test_roc_auc']:.4f} [{metrics['test_roc_auc_ci_low']:.4f}, {metrics['test_roc_auc_ci_high']:.4f}] | "
                f"PR-AUC={metrics['test_pr_auc']:.4f} | Brier={metrics['test_brier_score']:.4f} | "
                f"C={metrics['best_C']} | NonZero={metrics['n_nonzero_coefs']}/{metrics['n_total_coefs']}"
            )

            if cohort == "day30_active":
                primary_roc_data[name] = (test_prob, metrics)
                primary_y_test = test_df[TARGET_COL].to_numpy()
                if name in {"M2_Day30_Ridge_L2", "M3_Day30_Lasso_L1", "M4_Day30_Ridge_Interactions"}:
                    coef_frames.append(extract_sklearn_coefs(pipe, f"sklearn_{name}"))

        if cohort == "day30_active":
            print("\nFitting Statsmodels Econometric Logit (Odds Ratios, 95% CIs & LR Interaction Test)...")
            econ_table, lr_summary = fit_statsmodels_econometric_logit(train_df)
            coef_frames.insert(0, econ_table)
            print(
                f"  Pseudo-R2 (Main)={lr_summary['pseudo_r2_main']:.4f} -> "
                f"(+Interactions)={lr_summary['pseudo_r2_full']:.4f} | "
                f"LR Chi2({lr_summary['lr_df']})={lr_summary['lr_stat']:.2f}, "
                f"p={lr_summary['lr_p_value']:.4g}"
            )
            print("\n  Interaction Terms (Statsmodels Logit):")
            inter_rows = econ_table[econ_table["feature"].str.contains("_x_")]
            for _, r in inter_rows.iterrows():
                print(
                    f"    {r['feature']:26s} | beta={r['coef']:+.4f} | "
                    f"OR={r['odds_ratio']:.3f} [{r['or_ci_low_95']:.3f}, {r['or_ci_high_95']:.3f}] | "
                    f"p={r['p_value']:.4g}"
                )

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = OUTPUTS_DIR / "baseline_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    coefs_df = pd.concat(coef_frames, ignore_index=True)
    coefs_path = OUTPUTS_DIR / "econometric_coefficients.csv"
    coefs_df.to_csv(coefs_path, index=False)

    plot_path = OUTPUTS_DIR / "baseline_roc_and_odds.png"
    plot_roc_and_odds(primary_y_test, primary_roc_data, econ_table, plot_path)

    print(f"\nSaved metrics     : {metrics_path}")
    print(f"Saved coefficients: {coefs_path}")
    print(f"Saved figure      : {plot_path}")


if __name__ == "__main__":
    run_all_baselines()
