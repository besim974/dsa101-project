"""
Stage 3 · Part 3: TreeSHAP Explainability, Subgroup Fairness Audit & Mitigation
(Burak Bostancı — Explainability, Diagnostics & Visual Design)
DSA 101 Introduction to Data Science · Team Fun_Society

Consumes the standardized Part 2 handoff artifacts (outputs/shap_bundle.joblib and
outputs/test_predictions.csv) strictly on the held-out operational Day-30 cohort
(day30_active, N_test = 5,493) with zero test-set leakage:

  1. Exact TreeSHAP Explainability (M6_Day30_LightGBM):
     - Computes exact TreeSHAP values for all 5,493 held-out test enrollments
       and verifies mathematical additivity against raw LightGBM margins.
     - Aggregates one-hot categorical columns back to canonical raw features
       (DAY30_ALL_FEATURES) for clean attribution without OHE dilution.
     - Decomposes predictive power into Behavioral vs. Demographic vs. Course Context
       and disaggregates VLE interactions (Content vs. Forum vs. Quiz vs. Assignments).
     - Produces global importance, dependence/interaction, and local waterfall figures.

  2. Subgroup Fairness Audit (80% Four-Fifths Rule):
     - Audits False Positive Rate (FPR), Recall (TPR), FNR, Precision, Selection Rate,
       and ROC-AUC across imd_band, highest_education, gender, age_band, and disability
       at all three Part 2 operating points (tau=0.50, F1-opt=0.35, F2-opt=0.185).

  3. Concrete Fallback Mitigation (Zero-Leakage Fairness-Utility Trade-off):
     - Uses 5-fold student-grouped OOF predictions on train_df ONLY (never touching
       test_df during calibration) to evaluate:
         (a) Group-Specific Threshold Tuning (Equalized FPR across imd_band)
         (b) Kamiran-Calders Demographic Parity Re-Weighting
         (c) Combined Re-Weighting + Group-Specific Threshold Tuning

Outputs:
  - outputs/shap_feature_importance.csv
  - outputs/shap_summary_and_groups.png
  - outputs/shap_dependence_interactions.png
  - outputs/shap_local_waterfalls.png
  - outputs/fairness_audit_by_subgroup.csv
  - outputs/fairness_mitigation_comparison.csv
  - outputs/fairness_imd_and_mitigation.png
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import shap
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    COURSE_CONTEXT_CAT_COLS,
    COURSE_CONTEXT_NUM_COLS,
    DAY30_ALL_CAT_COLS,
    DAY30_ALL_FEATURES,
    DAY30_ALL_NUM_COLS,
    DAY30_BEHAVIORAL_NUM_COLS,
    DEMOGRAPHIC_CAT_COLS,
    DEMOGRAPHIC_NUM_COLS,
    EDUCATION_ORDER,
    IMD_ORDER,
    KEY_COLS,
    N_CV_FOLDS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    SHAP_BUNDLE_PATH,
    TARGET_COL,
    TEST_PREDICTIONS_CSV,
    assert_no_leakage,
    load_master_with_splits,
    load_model_bundle,
)

N_JOBS = min(4, os.cpu_count() or 4)
BEST_HYPERPARAMS_JSON = OUTPUTS_DIR / "best_hyperparams.json"

# ------------------------------------------------------------------
# Visual Styling (Consistent Publication Aesthetic)
# ------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e6ea",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    }
)

GROUP_COLORS = {
    "Early Behavioral (Day-30)": "#1f6f8b",
    "Course Context": "#d97706",
    "Static Demographic": "#7c3aed",
}

FEATURE_LABELS = {
    "clicks_first_30d": "Total Clicks (Days 0-30)",
    "clicks_days_0_14": "Clicks (Days 0-14)",
    "clicks_days_15_30": "Clicks (Days 15-30)",
    "click_trend_ratio_30d": "Engagement Trend (W3-4 / W1-2)",
    "clicks_pre_course": "Pre-Course Clicks (Day < 0)",
    "active_days_pre_course": "Pre-Course Active Days",
    "clicks_forum_30d": "Forum Clicks (Day 0-30)",
    "clicks_content_30d": "Content Reading Clicks (Day 0-30)",
    "clicks_quiz_30d": "Quiz Clicks (Day 0-30)",
    "clicks_homepage_30d": "Homepage Clicks (Day 0-30)",
    "clicks_url_30d": "External URL Clicks (Day 0-30)",
    "active_days_30d": "Active Study Days (Day 0-30)",
    "last_active_day_30d": "Last Active Day (<= Day 30)",
    "clicks_per_active_day_30d": "Clicks per Active Day",
    "has_30d_activity": "Any Activity in First 30d",
    "first_30d_avg_score": "First-30d Avg Assessment Score",
    "first_30d_submission_delay": "First-30d Submission Delay (Days)",
    "num_submissions_30d": "Assessments Submitted (Day 0-30)",
    "has_30d_submission": "Submitted Any Assessment (30d)",
    "submission_rate_30d": "First-30d Submission Rate",
    "code_module": "Course Module",
    "code_presentation": "Cohort / Semester",
    "module_presentation_length": "Module Length (Days)",
    "num_assessments_due_30d": "Assessments Due in First 30d",
    "days_before_start_registered": "Days Registered Before Start",
    "imd_band": "IMD Deprivation Band",
    "highest_education": "Highest Education Level",
    "age_band": "Age Band",
    "gender": "Gender",
    "region": "UK Region",
    "disability": "Disability Status",
    "num_of_prev_attempts": "Previous Module Attempts",
    "studied_credits": "Studied Credits Load",
}

VLE_SUBGROUP_MAP = {
    "first_30d_avg_score": "Early Assignments (Score & Timeliness)",
    "first_30d_submission_delay": "Early Assignments (Score & Timeliness)",
    "num_submissions_30d": "Early Assignments (Score & Timeliness)",
    "has_30d_submission": "Early Assignments (Score & Timeliness)",
    "submission_rate_30d": "Early Assignments (Score & Timeliness)",
    "clicks_first_30d": "Overall Activity & Recency",
    "clicks_days_0_14": "Overall Activity & Recency",
    "clicks_days_15_30": "Overall Activity & Recency",
    "click_trend_ratio_30d": "Overall Activity & Recency",
    "active_days_30d": "Overall Activity & Recency",
    "last_active_day_30d": "Overall Activity & Recency",
    "clicks_per_active_day_30d": "Overall Activity & Recency",
    "has_30d_activity": "Overall Activity & Recency",
    "clicks_content_30d": "VLE Content Reading",
    "clicks_forum_30d": "VLE Forum Participation",
    "clicks_quiz_30d": "VLE Quiz Practice",
    "clicks_homepage_30d": "VLE Navigation (Homepage/URL)",
    "clicks_url_30d": "VLE Navigation (Homepage/URL)",
    "clicks_pre_course": "Pre-Course Preparation",
    "active_days_pre_course": "Pre-Course Preparation",
}

IMD_ORDINAL = {
    "0-10%": 0,
    "10-20%": 1,
    "20-30%": 2,
    "30-40%": 3,
    "40-50%": 4,
    "50-60%": 5,
    "60-70%": 6,
    "70-80%": 7,
    "80-90%": 8,
    "90-100%": 9,
}


# ------------------------------------------------------------------
# Helpers: Feature Grouping & Metric Computation
# ------------------------------------------------------------------
def get_feature_group(raw_col: str) -> str:
    if raw_col in DAY30_BEHAVIORAL_NUM_COLS:
        return "Early Behavioral (Day-30)"
    if raw_col in COURSE_CONTEXT_CAT_COLS or raw_col in COURSE_CONTEXT_NUM_COLS:
        return "Course Context"
    if raw_col in DEMOGRAPHIC_CAT_COLS or raw_col in DEMOGRAPHIC_NUM_COLS:
        return "Static Demographic"
    return "Other"


def map_transformed_to_raw(
    transformed_names: list[str], raw_cols: list[str]
) -> dict[str, list[int]]:
    """Map each cleaned OHE/numeric transformed feature index back to its canonical raw column."""
    raw_set = set(raw_cols)
    cat_prefixes = sorted(DAY30_ALL_CAT_COLS, key=len, reverse=True)
    mapping: dict[str, list[int]] = {c: [] for c in raw_cols}

    for idx, t_name in enumerate(transformed_names):
        if t_name in raw_set:
            mapping[t_name].append(idx)
            continue
        matched = None
        for cat_col in cat_prefixes:
            if t_name.startswith(f"{cat_col}_"):
                matched = cat_col
                break
        if matched is None:
            raise ValueError(
                f"Could not map transformed feature '{t_name}' to any raw feature column."
            )
        mapping[matched].append(idx)

    mapped_total = sum(len(v) for v in mapping.values())
    assert mapped_total == len(transformed_names), (
        f"Mapped {mapped_total} columns != {len(transformed_names)} transformed features!"
    )
    return mapping


def extract_positive_class_shap(
    explainer: shap.TreeExplainer, X_mat: np.ndarray
) -> tuple[float, np.ndarray]:
    """Handle SHAP version differences (list vs 3D vs 2D output) cleanly for binary classifiers."""
    raw_sv = explainer.shap_values(X_mat)
    if isinstance(raw_sv, list):
        sv = np.asarray(raw_sv[1], dtype=np.float64)
    else:
        arr = np.asarray(raw_sv, dtype=np.float64)
        sv = arr[:, :, 1] if arr.ndim == 3 else arr

    ev = explainer.expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(ev, dtype=np.float64).ravel()
        base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base_val = float(ev)
    return base_val, sv


def compute_subgroup_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray
) -> dict:
    n = len(y_true)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else np.nan
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan
    sel_rate = float(np.mean(y_pred))
    auc = (
        float(roc_auc_score(y_true, y_prob))
        if (n_pos > 0 and n_neg > 0)
        else np.nan
    )
    return {
        "n": int(n),
        "n_at_risk": n_pos,
        "n_pass": n_neg,
        "base_rate": float(np.mean(y_true)),
        "mean_prob": float(np.mean(y_prob)),
        "roc_auc": auc,
        "selection_rate": sel_rate,
        "fpr": fpr,
        "fnr": fnr,
        "tpr_recall": tpr,
        "precision": prec,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_disparity_summary(
    df_eval: pd.DataFrame,
    group_col: str,
    y_pred: np.ndarray,
    exclude_groups: set[str] | None = None,
) -> dict:
    """Compute group-level FPR/SR disparity & 80% four-fifths rule summary."""
    exclude_groups = exclude_groups or set()
    y_true = df_eval[TARGET_COL].to_numpy()
    y_prob = df_eval["prob_best"].to_numpy()

    rows = []
    for g, idx in df_eval.groupby(group_col).groups.items():
        if str(g) in exclude_groups:
            continue
        pos = df_eval.index.get_indexer(idx)
        m = compute_subgroup_metrics(y_true[pos], y_prob[pos], y_pred[pos])
        m["group"] = str(g)
        rows.append(m)

    gdf = pd.DataFrame(rows)
    fpr_min, fpr_max = float(gdf["fpr"].min()), float(gdf["fpr"].max())
    sr_min, sr_max = float(gdf["selection_rate"].min()), float(gdf["selection_rate"].max())
    tpr_min, tpr_max = float(gdf["tpr_recall"].min()), float(gdf["tpr_recall"].max())

    overall = compute_subgroup_metrics(y_true, y_prob, y_pred)
    return {
        "overall_roc_auc": overall["roc_auc"],
        "overall_accuracy": overall["accuracy"],
        "overall_precision": overall["precision"],
        "overall_recall": overall["tpr_recall"],
        "overall_f1": overall["f1"],
        "overall_f2": overall["f2"],
        "overall_fpr": overall["fpr"],
        "overall_selection_rate": overall["selection_rate"],
        "min_group_fpr": fpr_min,
        "max_group_fpr": fpr_max,
        "fpr_gap": fpr_max - fpr_min,
        "fpr_four_fifths_ratio": (fpr_min / fpr_max) if fpr_max > 0 else 1.0,
        "passes_fpr_80_rule": bool((fpr_min / fpr_max) >= 0.80) if fpr_max > 0 else True,
        "min_group_sr": sr_min,
        "max_group_sr": sr_max,
        "sr_gap": sr_max - sr_min,
        "sr_four_fifths_ratio": (sr_min / sr_max) if sr_max > 0 else 1.0,
        "passes_sr_80_rule": bool((sr_min / sr_max) >= 0.80) if sr_max > 0 else True,
        "tpr_gap": tpr_max - tpr_min,
        "group_table": gdf,
    }


# ------------------------------------------------------------------
# Step 1: TreeSHAP Computation & Table Export
# ------------------------------------------------------------------
def run_treeshap_analysis(
    bundle: dict, test_df: pd.DataFrame
) -> tuple[float, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    raw_cols = bundle["raw_feature_cols"]
    feature_names = bundle["feature_names"]
    preprocessor = bundle["preprocessor"]
    estimator = bundle["estimator"]

    assert_no_leakage(raw_cols)

    X_test_t = preprocessor.transform(test_df[raw_cols])
    explainer = shap.TreeExplainer(estimator)
    base_value, shap_transformed = extract_positive_class_shap(explainer, X_test_t)

    # Mathematical additivity verification against raw LightGBM log-odds
    raw_margins = estimator.predict(X_test_t, raw_score=True)
    reconstructed = base_value + shap_transformed.sum(axis=1)
    max_err = float(np.max(np.abs(raw_margins - reconstructed)))
    assert max_err < 1e-3, f"TreeSHAP additivity check failed: max_err={max_err:.6f}"
    print(f"  [SHAP] Exact TreeSHAP verified on N={len(test_df):,} (max additivity error={max_err:.2e})")

    # Group OHE categorical SHAP values back to canonical raw features
    col_map = map_transformed_to_raw(feature_names, raw_cols)
    shap_grouped = np.zeros((len(test_df), len(raw_cols)), dtype=np.float64)
    for j, raw_col in enumerate(raw_cols):
        shap_grouped[:, j] = shap_transformed[:, col_map[raw_col]].sum(axis=1)

    grouped_err = float(np.max(np.abs((base_value + shap_grouped.sum(axis=1)) - raw_margins)))
    assert grouped_err < 1e-3, f"Grouped SHAP additivity check failed: {grouped_err:.6f}"

    y_test = test_df[TARGET_COL].to_numpy()
    mean_abs = np.mean(np.abs(shap_grouped), axis=0)
    total_importance = float(np.sum(mean_abs))

    rows = []
    for j, raw_col in enumerate(raw_cols):
        sv_col = shap_grouped[:, j]
        # Directionality via Spearman correlation for numeric features
        if raw_col in DAY30_ALL_NUM_COLS:
            vals = test_df[raw_col].to_numpy(dtype=float)
            valid = ~np.isnan(vals)
            if (
                np.sum(valid) > 10
                and np.nanstd(vals[valid]) > 0
                and np.std(sv_col[valid]) > 0
            ):
                rho, _ = spearmanr(vals[valid], sv_col[valid])
                spearman_val = float(rho)
            else:
                spearman_val = np.nan
        else:
            spearman_val = np.nan

        rows.append(
            {
                "feature": raw_col,
                "label": FEATURE_LABELS.get(raw_col, raw_col),
                "feature_group": get_feature_group(raw_col),
                "vle_subgroup": VLE_SUBGROUP_MAP.get(raw_col, get_feature_group(raw_col)),
                "n_transformed_cols": len(col_map[raw_col]),
                "mean_abs_shap": float(mean_abs[j]),
                "share_pct": float(100.0 * mean_abs[j] / total_importance),
                "mean_shap_at_risk": float(np.mean(sv_col[y_test == 1])),
                "mean_shap_pass": float(np.mean(sv_col[y_test == 0])),
                "spearman_r_value_vs_shap": spearman_val,
            }
        )

    imp_df = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.insert(0, "rank", np.arange(1, len(imp_df) + 1))

    out_csv = OUTPUTS_DIR / "shap_feature_importance.csv"
    imp_df.to_csv(out_csv, index=False)
    print(f"  [SHAP] Saved feature importance table: {out_csv}")

    # Also build transformed-level DataFrame for any fine-grained inspection
    shap_grouped_df = pd.DataFrame(shap_grouped, columns=raw_cols, index=test_df.index)
    return base_value, shap_grouped, X_test_t, imp_df, shap_grouped_df


# ------------------------------------------------------------------
# Step 2: SHAP Figures (Global Summary, Dependence, Local Waterfalls)
# ------------------------------------------------------------------
def plot_shap_summary_and_groups(imp_df: pd.DataFrame, out_path: Path) -> None:
    fig = plt.figure(figsize=(18.0, 8.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[0.85, 1.15], wspace=0.62, hspace=0.40)

    # Panel A (Left, spans both rows): Top-15 Canonical Features by mean(|SHAP|)
    ax_left = fig.add_subplot(gs[:, 0])
    top15 = imp_df.head(15).iloc[::-1]
    colors = [GROUP_COLORS[g] for g in top15["feature_group"]]
    bars = ax_left.barh(top15["label"], top15["mean_abs_shap"], color=colors, edgecolor="white", height=0.72)

    max_val = float(top15["mean_abs_shap"].max())
    for bar, (_, row) in zip(bars, top15.iterrows()):
        rho = row["spearman_r_value_vs_shap"]
        if pd.notna(rho):
            dir_sym = "↓ risk" if rho < -0.10 else ("↑ risk" if rho > 0.10 else "mixed")
            txt = f" {row['mean_abs_shap']:.3f} ({row['share_pct']:.1f}%) [{dir_sym}]"
        else:
            txt = f" {row['mean_abs_shap']:.3f} ({row['share_pct']:.1f}%) [cat.]"
        ax_left.text(
            bar.get_width() + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=8.3,
            color="#222222",
        )

    ax_left.set_xlim(0, max_val * 1.54)
    ax_left.set_xlabel("Mean |SHAP value| (log-odds impact on At-Risk probability)", fontsize=10, fontweight="bold")
    ax_left.set_title("A · Top-15 Predictors (Exact TreeSHAP, Grouped by Raw Feature)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax_left.grid(axis="x", alpha=0.6)

    legend_handles = [
        mpatches.Patch(color=c, label=lbl) for lbl, c in GROUP_COLORS.items()
    ]
    ax_left.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.6)

    # Panel B (Top-Right): Macro Feature Group Attribution Share
    ax_top_r = fig.add_subplot(gs[0, 1])
    grp_shares = (
        imp_df.groupby("feature_group", as_index=False)["share_pct"]
        .sum()
        .sort_values("share_pct", ascending=True)
    )
    g_colors = [GROUP_COLORS[g] for g in grp_shares["feature_group"]]
    g_bars = ax_top_r.barh(grp_shares["feature_group"], grp_shares["share_pct"], color=g_colors, height=0.56)
    for bar, val in zip(g_bars, grp_shares["share_pct"]):
        ax_top_r.text(
            bar.get_width() + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#111111",
        )
    ax_top_r.set_xlim(0, 100)
    ax_top_r.set_xlabel("Share of Total Predictive Attribution (%)", fontsize=9.5, fontweight="bold")
    ax_top_r.set_title("B · Behavioral vs. Context vs. Demographic Share", fontsize=11.2, fontweight="bold", loc="left", pad=8)
    ax_top_r.grid(axis="x", alpha=0.6)

    # Panel C (Bottom-Right): Behavioral Sub-Component Breakdown (Forum vs Content vs Assignments)
    ax_bot_r = fig.add_subplot(gs[1, 1])
    beh_df = imp_df[imp_df["feature_group"] == "Early Behavioral (Day-30)"]
    beh_total = float(beh_df["mean_abs_shap"].sum())
    sub_df = (
        beh_df.groupby("vle_subgroup", as_index=False)["mean_abs_shap"]
        .sum()
        .assign(
            pct_of_all=lambda d: 100.0 * d["mean_abs_shap"] / float(imp_df["mean_abs_shap"].sum()),
            pct_of_beh=lambda d: 100.0 * d["mean_abs_shap"] / beh_total,
        )
        .sort_values("pct_of_all", ascending=True)
    )
    palette = plt.cm.Blues(np.linspace(0.38, 0.85, len(sub_df)))
    s_bars = ax_bot_r.barh(sub_df["vle_subgroup"], sub_df["pct_of_all"], color=palette, height=0.64)
    s_max = float(sub_df["pct_of_all"].max())
    for bar, (_, row) in zip(s_bars, sub_df.iterrows()):
        ax_bot_r.text(
            bar.get_width() + s_max * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{row['pct_of_all']:.1f}% total ({row['pct_of_beh']:.0f}% of beh.)",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#1f2937",
        )
    ax_bot_r.set_xlim(0, s_max * 1.62)
    ax_bot_r.set_xlabel("Share of Total Model Attribution (%)", fontsize=9.5, fontweight="bold")
    ax_bot_r.set_title("C · Decomposing Early Behavioral Signals (Content vs. Forum vs. Assignments)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax_bot_r.grid(axis="x", alpha=0.6)

    fig.suptitle(
        "TreeSHAP Global Attribution — Day-30 LightGBM Early-Warning Model (Held-Out Test N = 5,493)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_shap_dependence_interactions(
    test_df: pd.DataFrame, shap_grouped_df: pd.DataFrame, out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    rng = np.random.default_rng(RANDOM_STATE)

    # Panel A: clicks_first_30d vs SHAP colored by IMD Deprivation Decile
    ax = axes[0, 0]
    x_raw = test_df["clicks_first_30d"].to_numpy(dtype=float)
    y_sv = shap_grouped_df["clicks_first_30d"].to_numpy(dtype=float)
    imd_num = test_df["imd_band"].map(IMD_ORDINAL).to_numpy(dtype=float)
    valid_imd = ~np.isnan(imd_num)
    x_cap = np.percentile(x_raw, 98.5)
    mask_a = valid_imd & (x_raw <= x_cap)
    sc = ax.scatter(
        x_raw[mask_a],
        y_sv[mask_a],
        c=imd_num[mask_a],
        cmap="coolwarm_r",
        s=10,
        alpha=0.52,
        edgecolors="none",
    )
    ax.axhline(0, color="#333333", linestyle="--", linewidth=0.9)
    # Rolling binned median curves for Most Deprived (0-20%) vs Least Deprived (80-100%)
    bins_a = np.quantile(x_raw[mask_a], np.linspace(0, 1, 13))
    bins_a = np.unique(bins_a)
    for grp_lbl, grp_mask, col in [
        ("Most Deprived IMD (0-20%)", mask_a & (imd_num <= 1), "#b91c1c"),
        ("Least Deprived IMD (80-100%)", mask_a & (imd_num >= 8), "#1d4ed8"),
    ]:
        bx, by = [], []
        for lo, hi in zip(bins_a[:-1], bins_a[1:]):
            m = grp_mask & (x_raw >= lo) & (x_raw <= hi)
            if np.sum(m) >= 15:
                bx.append(np.median(x_raw[m]))
                by.append(np.median(y_sv[m]))
        ax.plot(bx, by, "-o", color=col, linewidth=2.0, markersize=4, label=grp_lbl)
    cb = plt.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("IMD Decile (0=Most, 9=Least Deprived)", fontsize=8.5)
    ax.set_xlabel("First 30 Days Total Clicks (capped at 98.5th pct)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("SHAP Value for clicks_first_30d (log-odds)", fontsize=9.5, fontweight="bold")
    ax.set_title("A · Clicks vs. Risk Impact Stratified by Socioeconomic IMD", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax.grid(alpha=0.5)

    # Panel B: last_active_day_30d vs SHAP colored by active_days_30d
    ax = axes[0, 1]
    x_b = test_df["last_active_day_30d"].to_numpy(dtype=float)
    y_b = shap_grouped_df["last_active_day_30d"].to_numpy(dtype=float)
    c_b = test_df["active_days_30d"].to_numpy(dtype=float)
    jitter = rng.uniform(-0.25, 0.25, size=len(x_b))
    sc_b = ax.scatter(
        x_b + jitter,
        y_b,
        c=c_b,
        cmap="viridis",
        s=10,
        alpha=0.52,
        edgecolors="none",
    )
    ax.axhline(0, color="#333333", linestyle="--", linewidth=0.9)
    cb_b = plt.colorbar(sc_b, ax=ax, pad=0.02)
    cb_b.set_label("Active Study Days in First 30d", fontsize=8.5)
    ax.set_xlabel("Last Active Day Within First 30 Days (-1 = No Activity)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("SHAP Value for last_active_day_30d (log-odds)", fontsize=9.5, fontweight="bold")
    ax.set_title("B · Recency Cliff: Disengaging Before Day 20 Sharply Raises Risk", fontsize=10.8, fontweight="bold", loc="left")
    ax.grid(alpha=0.5)

    # Panel C: first_30d_avg_score vs SHAP colored by submission_rate_30d
    ax = axes[1, 0]
    x_c = test_df["first_30d_avg_score"].to_numpy(dtype=float)
    y_c = shap_grouped_df["first_30d_avg_score"].to_numpy(dtype=float)
    c_c = test_df["submission_rate_30d"].to_numpy(dtype=float)
    nan_mask = np.isnan(x_c)
    valid_c = ~nan_mask
    sc_c = ax.scatter(
        x_c[valid_c],
        y_c[valid_c],
        c=c_c[valid_c],
        cmap="plasma",
        s=11,
        alpha=0.55,
        edgecolors="none",
    )
    # Plot missing-score students at x = -8 so NaN impact is visible
    ax.scatter(
        np.full(np.sum(nan_mask), -7.0) + rng.uniform(-1.8, 1.8, size=np.sum(nan_mask)),
        y_c[nan_mask],
        color="#6b7280",
        s=9,
        alpha=0.35,
        label=f"No Graded Submission Yet (n={np.sum(nan_mask):,})",
    )
    ax.axhline(0, color="#333333", linestyle="--", linewidth=0.9)
    ax.axvline(40, color="#dc2626", linestyle=":", linewidth=1.1, label="Passing Score Threshold (40)")
    cb_c = plt.colorbar(sc_c, ax=ax, pad=0.02)
    cb_c.set_label("First-30d Submission Rate", fontsize=8.5)
    ax.set_xlabel("First 30 Days Avg Assessment Score (NaN shown at left)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("SHAP Value for first_30d_avg_score (log-odds)", fontsize=9.5, fontweight="bold")
    ax.set_title("C · Early Assessment Score & Missing-Submission Penalty", fontsize=10.8, fontweight="bold", loc="left")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)
    ax.grid(alpha=0.5)

    # Panel D: clicks_content_30d vs SHAP colored by clicks_forum_30d
    ax = axes[1, 1]
    x_d = test_df["clicks_content_30d"].to_numpy(dtype=float)
    y_d = shap_grouped_df["clicks_content_30d"].to_numpy(dtype=float)
    c_d = np.log1p(test_df["clicks_forum_30d"].to_numpy(dtype=float))
    x_d_cap = np.percentile(x_d, 98.5)
    mask_d = x_d <= x_d_cap
    sc_d = ax.scatter(
        x_d[mask_d],
        y_d[mask_d],
        c=c_d[mask_d],
        cmap="YlGnBu",
        s=11,
        alpha=0.55,
        edgecolors="none",
    )
    ax.axhline(0, color="#333333", linestyle="--", linewidth=0.9)
    cb_d = plt.colorbar(sc_d, ax=ax, pad=0.02)
    cb_d.set_label("log(1 + Forum Clicks in First 30d)", fontsize=8.5)
    ax.set_xlabel("VLE Content Reading Clicks in First 30d (capped at 98.5th pct)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("SHAP Value for clicks_content_30d (log-odds)", fontsize=9.5, fontweight="bold")
    ax.set_title("D · Content Reading vs. Collaborative Forum Interaction", fontsize=10.8, fontweight="bold", loc="left")
    ax.grid(alpha=0.5)

    fig.suptitle(
        "TreeSHAP Behavioral Dependence & Socioeconomic Interaction Plots (Held-Out Test N = 5,493)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_local_waterfalls(
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    base_value: float,
    shap_grouped_df: pd.DataFrame,
    threshold: float,
    out_path: Path,
) -> None:
    """Plot 3 representative individual student SHAP attributions (TP, TN, Disadvantaged FP)."""
    y_true = preds_df[TARGET_COL].to_numpy()
    y_prob = preds_df["prob_best"].to_numpy()
    y_pred = (y_prob >= threshold).astype(int)
    imd_vals = preds_df["imd_band"].to_numpy()

    # Case 1: High-confidence True Positive (At-Risk student correctly flagged)
    tp_idx = np.where((y_true == 1) & (y_pred == 1) & (y_prob >= 0.75) & (y_prob <= 0.90))[0]
    i_tp = int(tp_idx[len(tp_idx) // 2]) if len(tp_idx) > 0 else int(np.argmax(y_prob * y_true))

    # Case 2: High-confidence True Negative (Passing student correctly cleared)
    tn_idx = np.where((y_true == 0) & (y_pred == 0) & (y_prob >= 0.08) & (y_prob <= 0.18))[0]
    i_tn = int(tn_idx[len(tn_idx) // 2]) if len(tn_idx) > 0 else int(np.argmin(y_prob + y_true))

    # Case 3: Disadvantaged False Positive (IMD 0-20%, actually Passed, wrongly flagged at risk)
    fp_dis_idx = np.where(
        (y_true == 0)
        & (y_pred == 1)
        & np.isin(imd_vals, ["0-10%", "10-20%"])
        & (y_prob >= threshold + 0.05)
        & (y_prob <= 0.65)
    )[0]
    if len(fp_dis_idx) == 0:
        fp_dis_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    i_fp = int(fp_dis_idx[len(fp_dis_idx) // 2])

    cases = [
        ("Case 1 · High-Risk True Positive (TP)", i_tp, "#b91c1c"),
        ("Case 2 · Low-Risk True Negative (TN)", i_tn, "#15803d"),
        ("Case 3 · Disadvantaged False Positive (FP)", i_fp, "#b45309"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.0))
    base_prob = float(expit(base_value))

    compact_labels = {
        "first_30d_avg_score": "First-30d Avg Score",
        "first_30d_submission_delay": "Submission Delay (Days)",
        "submission_rate_30d": "Submission Rate (30d)",
        "last_active_day_30d": "Last Active Day (<=30d)",
        "active_days_30d": "Active Study Days (30d)",
        "days_before_start_registered": "Days Reg. Before Start",
        "clicks_pre_course": "Pre-Course Clicks",
        "highest_education": "Highest Education",
        "imd_band": "IMD Deprivation Band",
        "module_presentation_length": "Module Length (Days)",
        "studied_credits": "Studied Credits",
    }

    for ax, (title, pos, title_col) in zip(axes, cases):
        row_test = test_df.iloc[pos]
        row_pred = preds_df.iloc[pos]
        sv_series = shap_grouped_df.iloc[pos]

        top_feats = sv_series.abs().sort_values(ascending=False).head(8).index.tolist()
        other_sum = float(sv_series.drop(index=top_feats).sum())

        labels, vals = [], []
        for f in top_feats:
            raw_v = row_test[f]
            if isinstance(raw_v, (float, np.floating)):
                v_str = "NaN" if np.isnan(raw_v) else f"{raw_v:.1f}"
            else:
                v_str = str(raw_v)
            if len(v_str) > 19:
                v_str = v_str[:18] + "…"
            short_lbl = compact_labels.get(f, FEATURE_LABELS.get(f, f))
            labels.append(f"{short_lbl}\n= {v_str}")
            vals.append(float(sv_series[f]))

        n_other = len(sv_series) - len(top_feats)
        labels.append(f"Other {n_other} features")
        vals.append(other_sum)

        labels = labels[::-1]
        vals = vals[::-1]
        bar_cols = ["#dc2626" if v > 0 else "#2563eb" for v in vals]

        bars = ax.barh(labels, vals, color=bar_cols, height=0.68, alpha=0.88)
        ax.axvline(0, color="#222222", linewidth=0.9)
        lim = max(abs(min(vals)), abs(max(vals)), 0.35) * 1.35
        ax.set_xlim(-lim, lim)
        for bar, v in zip(bars, vals):
            offset = lim * 0.03 if v >= 0 else -lim * 0.03
            ha = "left" if v >= 0 else "right"
            ax.text(
                v + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{v:+.2f}",
                va="center",
                ha=ha,
                fontsize=8.0,
                fontweight="bold",
                color="#111111",
            )

        edu_disp = str(row_pred["highest_education"])
        if len(edu_disp) > 20:
            edu_disp = edu_disp[:19] + "…"
        subtitle = (
            f"Actual: {row_pred['final_result']} | Pred Prob: {row_pred['prob_best']:.2f} "
            f"(Base: {base_prob:.2f})\n"
            f"IMD: {row_pred['imd_band']} | Edu: {edu_disp} | "
            f"Module: {row_pred['code_module']}"
        )
        ax.set_title(f"{title}\n{subtitle}", fontsize=9.6, fontweight="bold", color=title_col, pad=10)
        ax.set_xlabel("SHAP Contribution (log-odds; + Red = Higher Risk)", fontsize=8.8)
        ax.tick_params(axis="y", labelsize=7.9)
        ax.grid(axis="x", alpha=0.5)

    fig.suptitle(
        f"Local Student-Level TreeSHAP Explanations (Operating Threshold τ = {threshold:.2f})",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------
# Step 3: Subgroup Fairness Audit (80% Four-Fifths Rule)
# ------------------------------------------------------------------
def run_subgroup_fairness_audit(
    preds_df: pd.DataFrame, metrics: dict
) -> pd.DataFrame:
    axes_spec = [
        ("imd_band", IMD_ORDER),
        ("highest_education", EDUCATION_ORDER),
        ("gender", ["F", "M"]),
        ("age_band", ["0-35", "35-55", "55<="]),
        ("disability", ["N", "Y"]),
    ]

    op_points = [
        ("default_0.50", 0.50, "pred_05"),
        ("f1_opt", float(metrics["cv_opt_threshold_f1"]), "pred_f1_opt"),
        ("f2_opt", float(metrics["cv_opt_threshold_f2"]), "pred_f2_opt"),
    ]

    all_rows = []
    for axis_col, canonical_order in axes_spec:
        present_vals = [v for v in canonical_order if v in set(preds_df[axis_col].astype(str))]
        extra_vals = sorted(set(preds_df[axis_col].astype(str)) - set(present_vals))
        ordered_groups = present_vals + extra_vals

        for op_name, tau, pred_col in op_points:
            axis_rows = []
            for g in ordered_groups:
                sub = preds_df[preds_df[axis_col].astype(str) == g]
                if len(sub) == 0:
                    continue
                m = compute_subgroup_metrics(
                    sub[TARGET_COL].to_numpy(),
                    sub["prob_best"].to_numpy(),
                    sub[pred_col].to_numpy(),
                )
                m["axis"] = axis_col
                m["subgroup"] = g
                m["operating_point"] = op_name
                m["threshold"] = tau
                axis_rows.append(m)

            adf = pd.DataFrame(axis_rows)
            # Compute four-fifths ratios excluding 'Unknown' and tiny groups (n < 30) for reference stability
            valid_ref = adf[(adf["subgroup"] != "Unknown") & (adf["n"] >= 30)]
            min_fpr = float(valid_ref["fpr"].min())
            max_fpr = float(valid_ref["fpr"].max())
            min_sr = float(valid_ref["selection_rate"].min())
            max_sr = float(valid_ref["selection_rate"].max())

            adf["fpr_ratio_min_over_group"] = np.where(adf["fpr"] > 0, min_fpr / adf["fpr"], 1.0)
            adf["sr_ratio_min_over_group"] = np.where(
                adf["selection_rate"] > 0, min_sr / adf["selection_rate"], 1.0
            )
            adf["axis_min_over_max_fpr"] = (min_fpr / max_fpr) if max_fpr > 0 else 1.0
            adf["axis_min_over_max_sr"] = (min_sr / max_sr) if max_sr > 0 else 1.0
            adf["passes_group_fpr_80_rule"] = adf["fpr_ratio_min_over_group"] >= 0.80
            adf["passes_axis_fpr_80_rule"] = adf["axis_min_over_max_fpr"] >= 0.80
            adf["passes_axis_sr_80_rule"] = adf["axis_min_over_max_sr"] >= 0.80
            all_rows.append(adf)

    fairness_df = pd.concat(all_rows, ignore_index=True)
    col_order = [
        "axis",
        "subgroup",
        "operating_point",
        "threshold",
        "n",
        "n_at_risk",
        "n_pass",
        "base_rate",
        "mean_prob",
        "roc_auc",
        "selection_rate",
        "fpr",
        "fnr",
        "tpr_recall",
        "precision",
        "f1",
        "f2",
        "accuracy",
        "fpr_ratio_min_over_group",
        "sr_ratio_min_over_group",
        "axis_min_over_max_fpr",
        "axis_min_over_max_sr",
        "passes_group_fpr_80_rule",
        "passes_axis_fpr_80_rule",
        "passes_axis_sr_80_rule",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    fairness_df = fairness_df[col_order]
    out_csv = OUTPUTS_DIR / "fairness_audit_by_subgroup.csv"
    fairness_df.to_csv(out_csv, index=False)
    print(f"  [Fairness] Saved full subgroup audit table: {out_csv}")
    return fairness_df


# ------------------------------------------------------------------
# Step 4: Zero-Leakage Fallback Mitigation (Train-OOF Only Calibration)
# ------------------------------------------------------------------
def _load_lgbm_day30_params() -> dict:
    with open(BEST_HYPERPARAMS_JSON, "r", encoding="utf-8") as f:
        hp = json.load(f)
    return dict(hp["day30_active__M6_Day30_LightGBM"])


def _compute_kamiran_calders_weights(
    groups: pd.Series, y: np.ndarray
) -> np.ndarray:
    """
    Kamiran & Calders (2012) inverse-propensity demographic parity re-weighting:
        w(g, y) = [P(G = g) * P(Y = y)] / P(G = g, Y = y)
    Computed strictly on training fold rows.
    """
    n = len(y)
    g_arr = groups.astype(str).to_numpy()
    weights = np.ones(n, dtype=np.float64)
    for g in np.unique(g_arr):
        g_mask = g_arr == g
        p_g = np.mean(g_mask)
        for y_val in (0, 1):
            gy_mask = g_mask & (y == y_val)
            p_y = np.mean(y == y_val)
            p_gy = np.mean(gy_mask)
            if p_gy > 0:
                weights[gy_mask] = (p_g * p_y) / p_gy
    return weights


def _get_oof_probs_and_reweighted_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    bundle: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Build strictly out-of-fold probabilities on train_df (using the exact Part 2
    hyperparameters and 5 student-grouped CV folds) for:
      1) Standard unweighted LightGBM (for zero-leakage group threshold calibration)
      2) Kamiran-Calders re-weighted LightGBM (for demographic parity mitigation)
    """
    raw_cols = bundle["raw_feature_cols"]
    base_pre = bundle["preprocessor"]
    lgb_params = _load_lgbm_day30_params()
    y_train = train_df[TARGET_COL].to_numpy()
    folds = train_df["cv_fold"].to_numpy()

    oof_std = np.zeros(len(train_df), dtype=np.float64)
    oof_rw = np.zeros(len(train_df), dtype=np.float64)

    for k in range(N_CV_FOLDS):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]

        pre_fold = clone(base_pre)
        X_tr = pre_fold.fit_transform(train_df.iloc[tr_idx][raw_cols])
        X_va = pre_fold.transform(train_df.iloc[va_idx][raw_cols])
        y_tr = y_train[tr_idx]

        # Standard unweighted fold model
        clf_std = lgb.LGBMClassifier(
            **lgb_params,
            objective="binary",
            random_state=RANDOM_STATE + k,
            n_jobs=N_JOBS,
            verbose=-1,
        )
        clf_std.fit(X_tr, y_tr)
        oof_std[va_idx] = clf_std.predict_proba(X_va)[:, 1]

        # Kamiran-Calders re-weighted fold model (weights computed on fold train ONLY)
        w_tr = _compute_kamiran_calders_weights(train_df.iloc[tr_idx]["imd_band"], y_tr)
        clf_rw = lgb.LGBMClassifier(
            **lgb_params,
            objective="binary",
            random_state=RANDOM_STATE + 100 + k,
            n_jobs=N_JOBS,
            verbose=-1,
        )
        clf_rw.fit(X_tr, y_tr, sample_weight=w_tr)
        oof_rw[va_idx] = clf_rw.predict_proba(X_va)[:, 1]

    # Select F1-optimal global threshold for the re-weighted model strictly on OOF
    thresholds = np.linspace(0.15, 0.85, 141)
    best_t_rw, best_f1_rw = 0.35, -1.0
    for t in thresholds:
        s = f1_score(y_train, (oof_rw >= t).astype(int), zero_division=0)
        if s > best_f1_rw:
            best_f1_rw = s
            best_t_rw = float(t)

    # Fit final re-weighted LightGBM on full train_df and predict on held-out test_df
    pre_full = clone(base_pre)
    X_tr_full = pre_full.fit_transform(train_df[raw_cols])
    X_te_full = pre_full.transform(test_df[raw_cols])
    w_full = _compute_kamiran_calders_weights(train_df["imd_band"], y_train)

    clf_rw_full = lgb.LGBMClassifier(
        **lgb_params,
        objective="binary",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=-1,
    )
    clf_rw_full.fit(X_tr_full, y_train, sample_weight=w_full)
    test_prob_rw = clf_rw_full.predict_proba(X_te_full)[:, 1]

    return oof_std, oof_rw, test_prob_rw, round(best_t_rw, 4)


def _calibrate_equalized_fpr_thresholds(
    train_groups: pd.Series,
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    target_fpr: float,
) -> dict[str, float]:
    """
    Calibrate one decision threshold tau_g per subgroup strictly on training OOF
    negative examples (y == 0) so each group achieves the same target FPR.
    """
    g_arr = train_groups.astype(str).to_numpy()
    taus: dict[str, float] = {}
    q = float(np.clip(1.0 - target_fpr, 0.01, 0.99))
    global_neg_probs = oof_probs[y_train == 0]
    fallback_tau = float(np.quantile(global_neg_probs, q))

    for g in np.unique(g_arr):
        neg_mask = (g_arr == g) & (y_train == 0)
        if np.sum(neg_mask) >= 30:
            taus[str(g)] = round(float(np.quantile(oof_probs[neg_mask], q)), 4)
        else:
            taus[str(g)] = round(fallback_tau, 4)
    return taus


def _apply_group_thresholds(
    groups: pd.Series, probs: np.ndarray, taus: dict[str, float], fallback_tau: float
) -> np.ndarray:
    t_vec = np.array([taus.get(str(g), fallback_tau) for g in groups], dtype=np.float64)
    return (probs >= t_vec).astype(int)


def run_fairness_mitigation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    bundle: dict,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, float]]:
    tau_global = float(bundle["threshold"])
    y_train = train_df[TARGET_COL].to_numpy()

    print("  [Mitigation] Computing 5-fold student-grouped OOF probabilities (train-only calibration)...")
    oof_std, oof_rw, test_prob_rw, tau_rw_global = _get_oof_probs_and_reweighted_test(
        train_df, test_df, bundle
    )

    # Target FPR = standard model's OOF FPR at global F1-optimal threshold
    oof_pred_std = (oof_std >= tau_global).astype(int)
    tn_o, fp_o, _, _ = confusion_matrix(y_train, oof_pred_std).ravel()
    target_fpr = float(fp_o / (fp_o + tn_o))
    print(f"  [Mitigation] Train-OOF target FPR @ global τ={tau_global:.2f}: {target_fpr:.4f}")

    # Calibrate Equalized-FPR thresholds strictly on train OOF
    taus_std_eqfpr = _calibrate_equalized_fpr_thresholds(
        train_df["imd_band"], y_train, oof_std, target_fpr
    )
    taus_rw_eqfpr = _calibrate_equalized_fpr_thresholds(
        train_df["imd_band"], y_train, oof_rw, target_fpr
    )

    # Apply to held-out test set (N = 5,493)
    eval_std = preds_df.copy()
    eval_rw = preds_df.copy()
    eval_rw["prob_best"] = test_prob_rw

    strategies = [
        (
            "1_Baseline_Global_F1Opt",
            f"Unweighted LightGBM (Global τ={tau_global:.2f})",
            eval_std,
            (eval_std["prob_best"].to_numpy() >= tau_global).astype(int),
        ),
        (
            "2_Equalized_FPR_GroupThresholds",
            "Unweighted LightGBM + IMD Group Thresholds (Equalized FPR)",
            eval_std,
            _apply_group_thresholds(
                eval_std["imd_band"], eval_std["prob_best"].to_numpy(), taus_std_eqfpr, tau_global
            ),
        ),
        (
            "3_Demographic_Parity_ReWeighting",
            f"Kamiran-Calders Re-Weighted LightGBM (Global τ={tau_rw_global:.2f})",
            eval_rw,
            (eval_rw["prob_best"].to_numpy() >= tau_rw_global).astype(int),
        ),
        (
            "4_Combined_ReWeighting_GroupThresholds",
            "Kamiran-Calders Re-Weighting + IMD Group Thresholds",
            eval_rw,
            _apply_group_thresholds(
                eval_rw["imd_band"], eval_rw["prob_best"].to_numpy(), taus_rw_eqfpr, tau_rw_global
            ),
        ),
    ]

    summary_rows = []
    group_tables: dict[str, pd.DataFrame] = {}

    for key, desc, df_ev, y_pred in strategies:
        res = compute_disparity_summary(df_ev, "imd_band", y_pred, exclude_groups={"Unknown"})
        group_tables[key] = res.pop("group_table")
        row = {"strategy_id": key, "strategy": desc, **res}
        summary_rows.append(row)

    comp_df = pd.DataFrame(summary_rows)
    out_csv = OUTPUTS_DIR / "fairness_mitigation_comparison.csv"
    comp_df.to_csv(out_csv, index=False)
    print(f"  [Mitigation] Saved before/after fairness-utility comparison: {out_csv}")
    return comp_df, group_tables, taus_std_eqfpr


def plot_fairness_and_mitigation(
    fairness_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    group_tables: dict[str, pd.DataFrame],
    taus_eqfpr: dict[str, float],
    tau_global: float,
    out_path: Path,
) -> None:
    imd_known = [g for g in IMD_ORDER if g != "Unknown"]
    x_pos = np.arange(len(imd_known))

    # Extract baseline IMD metrics at F1-opt
    base_imd = (
        fairness_df[
            (fairness_df["axis"] == "imd_band")
            & (fairness_df["operating_point"] == "f1_opt")
            & (fairness_df["subgroup"].isin(imd_known))
        ]
        .set_index("subgroup")
        .reindex(imd_known)
    )

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))

    # Panel A (Left): Baseline Audit across IMD Deprivation Deciles
    ax = axes[0]
    ax.plot(x_pos, base_imd["fpr"] * 100, "-o", color="#dc2626", linewidth=2.3, markersize=6.5, label="False Positive Rate (FPR — Wrongly Flagged)")
    ax.plot(x_pos, base_imd["tpr_recall"] * 100, "-s", color="#1f6f8b", linewidth=2.1, markersize=6, label="True Positive Rate (Recall)")
    ax.plot(x_pos, base_imd["base_rate"] * 100, "--^", color="#6b7280", linewidth=1.6, markersize=5.5, label="Actual At-Risk Base Rate")

    min_fpr_pct = float(base_imd["fpr"].min() * 100)
    upper_80_pct = min_fpr_pct / 0.80
    ax.axhspan(min_fpr_pct, upper_80_pct, color="#22c55e", alpha=0.12, label=f"80% Four-Fifths Parity Band ({min_fpr_pct:.1f}%–{upper_80_pct:.1f}%)")
    ax.axhline(upper_80_pct, color="#15803d", linestyle=":", linewidth=1.2)

    for i, (fpr_pct, br_pct) in enumerate(zip(base_imd["fpr"] * 100, base_imd["base_rate"] * 100)):
        if fpr_pct >= br_pct:
            ax.text(i, fpr_pct + 2.0, f"{fpr_pct:.1f}%", ha="center", va="bottom", fontsize=7.8, color="#991b1b", fontweight="bold")
        else:
            ax.text(i, fpr_pct - 2.3, f"{fpr_pct:.1f}%", ha="center", va="top", fontsize=7.8, color="#991b1b", fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(imd_known, rotation=32, ha="right", fontsize=8.8)
    ax.set_ylim(0, 100)
    ax.set_xlabel("IMD Socioeconomic Deprivation Decile (0-10% = Most Deprived → 90-100% = Least)", fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Rate (%)", fontsize=9.8, fontweight="bold")
    ax.set_title(f"A · Baseline Fairness Audit Across IMD Deciles (Global τ = {tau_global:.2f})", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white")
    ax.grid(alpha=0.5)

    # Panel B (Right): Mitigation Before vs After (Equalized FPR & Re-Weighting)
    ax2 = axes[1]
    gt_base = group_tables["1_Baseline_Global_F1Opt"].set_index("group").reindex(imd_known)
    gt_eq = group_tables["2_Equalized_FPR_GroupThresholds"].set_index("group").reindex(imd_known)
    gt_rw = group_tables["3_Demographic_Parity_ReWeighting"].set_index("group").reindex(imd_known)
    gt_comb = group_tables["4_Combined_ReWeighting_GroupThresholds"].set_index("group").reindex(imd_known)

    ax2.plot(x_pos, gt_base["fpr"] * 100, "-o", color="#dc2626", linewidth=2.2, markersize=6, label="1. Baseline (Global τ=0.35)")
    ax2.plot(x_pos, gt_rw["fpr"] * 100, "--d", color="#d97706", linewidth=1.9, markersize=5.5, label="2. Demographic Parity Re-Weighting")
    ax2.plot(x_pos, gt_eq["fpr"] * 100, "-s", color="#15803d", linewidth=2.4, markersize=6.2, label="3. Equalized-FPR Group Thresholds (OOF-tuned)")
    ax2.plot(x_pos, gt_comb["fpr"] * 100, ":^", color="#2563eb", linewidth=1.9, markersize=5.5, label="4. Combined (Re-Weighting + Group Thresholds)")

    # Show OOF-calibrated group thresholds directly under each IMD tick label (zero overlap)
    xtick_lbls_b = [f"{g}\n(τ={taus_eqfpr.get(g, tau_global):.2f})" for g in imd_known]
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(xtick_lbls_b, rotation=32, ha="right", fontsize=8.2)
    ax2.set_ylim(0, max(65, float(gt_base["fpr"].max() * 100) + 14))
    ax2.set_xlabel("IMD Deprivation Decile & OOF-Calibrated Equalized-FPR Threshold (τ_g)", fontsize=9.3, fontweight="bold")
    ax2.set_ylabel("False Positive Rate — FPR (%)", fontsize=9.8, fontweight="bold")
    ax2.set_title("B · Fallback Mitigation: Before vs. After FPR Across IMD Deciles", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax2.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white")
    ax2.grid(alpha=0.5)

    # Trade-off summary box
    b_row = comp_df.loc[comp_df["strategy_id"] == "1_Baseline_Global_F1Opt"].iloc[0]
    e_row = comp_df.loc[comp_df["strategy_id"] == "2_Equalized_FPR_GroupThresholds"].iloc[0]
    r_row = comp_df.loc[comp_df["strategy_id"] == "3_Demographic_Parity_ReWeighting"].iloc[0]
    c_row = comp_df.loc[comp_df["strategy_id"] == "4_Combined_ReWeighting_GroupThresholds"].iloc[0]

    box_txt = (
        "Fairness-Utility Trade-off (Held-Out Test N=5,493, Known IMD):\n"
        f"• Baseline Global  : FPR Gap={b_row['fpr_gap']*100:4.1f}pp | 4/5 Ratio={b_row['fpr_four_fifths_ratio']:.2f} | F1={b_row['overall_f1']:.3f} | Rec={b_row['overall_recall']:.3f}\n"
        f"• Re-Weighting     : FPR Gap={r_row['fpr_gap']*100:4.1f}pp | 4/5 Ratio={r_row['fpr_four_fifths_ratio']:.2f} | F1={r_row['overall_f1']:.3f} | Rec={r_row['overall_recall']:.3f}\n"
        f"• Equalized-FPR τ_g: FPR Gap={e_row['fpr_gap']*100:4.1f}pp | 4/5 Ratio={e_row['fpr_four_fifths_ratio']:.2f} | F1={e_row['overall_f1']:.3f} | Rec={e_row['overall_recall']:.3f}\n"
        f"• Combined         : FPR Gap={c_row['fpr_gap']*100:4.1f}pp | 4/5 Ratio={c_row['fpr_four_fifths_ratio']:.2f} | F1={c_row['overall_f1']:.3f} | Rec={c_row['overall_recall']:.3f}"
    )
    fig.text(
        0.5,
        -0.06,
        box_txt,
        ha="center",
        va="top",
        fontsize=8.6,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.suptitle(
        "Subgroup Fairness Audit & Socioeconomic Confounding Mitigation (OULAD Day-30 Early Warning)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ------------------------------------------------------------------
# Main Execution Pipeline
# ------------------------------------------------------------------
def run_part3_pipeline() -> None:
    print("=" * 76)
    print("Stage 3 · Part 3: TreeSHAP Explainability & Subgroup Fairness Audit")
    print("=" * 76)

    assert SHAP_BUNDLE_PATH.exists(), f"Missing Part 2 handoff bundle: {SHAP_BUNDLE_PATH}"
    assert TEST_PREDICTIONS_CSV.exists(), f"Missing Part 2 predictions: {TEST_PREDICTIONS_CSV}"

    bundle = load_model_bundle(SHAP_BUNDLE_PATH)
    assert bundle["cohort"] == "day30_active", f"Unexpected bundle cohort: {bundle['cohort']}"
    assert_no_leakage(bundle["raw_feature_cols"])

    train_df, test_df = load_master_with_splits("day30_active")
    preds_df = pd.read_csv(TEST_PREDICTIONS_CSV)

    # Align test_df and preds_df strictly on composite primary key
    test_df = test_df.reset_index(drop=True)
    preds_df = (
        test_df[KEY_COLS]
        .merge(preds_df, on=KEY_COLS, how="inner", validate="one_to_one")
    )
    assert len(preds_df) == len(test_df), "Row mismatch between test_df and test_predictions.csv!"

    # Verify bundle predictions reproduce Part 2 test_predictions.csv exactly
    X_test_check = bundle["preprocessor"].transform(test_df[bundle["raw_feature_cols"]])
    recomputed_probs = bundle["estimator"].predict_proba(X_test_check)[:, 1]
    max_prob_diff = float(np.max(np.abs(recomputed_probs - preds_df["prob_best"].to_numpy())))
    assert max_prob_diff < 1e-5, f"Bundle probability mismatch: max_diff={max_prob_diff}"
    print(
        f"  [Init] Loaded {bundle['model_name']} ({bundle['cohort']}) | "
        f"Test N={len(test_df):,} | τ_F1={bundle['threshold']:.2f} | "
        f"Prob match verified (max_diff={max_prob_diff:.2e})"
    )

    # 1. Exact TreeSHAP
    print("\n[1/3] Running Exact TreeSHAP Explainability Analysis...")
    base_value, _, _, imp_df, shap_grouped_df = run_treeshap_analysis(bundle, test_df)

    # Print key SHAP findings
    grp_summary = imp_df.groupby("feature_group")["share_pct"].sum().sort_values(ascending=False)
    print("  Macro Feature Group Attribution Shares:")
    for g_name, pct in grp_summary.items():
        print(f"    - {g_name:28s}: {pct:5.2f}%")
    print("  Top-8 Canonical Features (by mean |SHAP|):")
    for _, r in imp_df.head(8).iterrows():
        print(f"    {int(r['rank']):2d}. {r['feature']:28s} ({r['feature_group'][:11]:11s}) | mean|SHAP|={r['mean_abs_shap']:.4f} ({r['share_pct']:5.2f}%)")

    fig_shap_summary = OUTPUTS_DIR / "shap_summary_and_groups.png"
    fig_shap_dep = OUTPUTS_DIR / "shap_dependence_interactions.png"
    fig_shap_wf = OUTPUTS_DIR / "shap_local_waterfalls.png"

    plot_shap_summary_and_groups(imp_df, fig_shap_summary)
    plot_shap_dependence_interactions(test_df, shap_grouped_df, fig_shap_dep)
    plot_local_waterfalls(
        test_df, preds_df, base_value, shap_grouped_df, float(bundle["threshold"]), fig_shap_wf
    )
    print(f"  [SHAP] Saved figures: {fig_shap_summary.name}, {fig_shap_dep.name}, {fig_shap_wf.name}")

    # 2. Subgroup Fairness Audit
    print("\n[2/3] Running Subgroup Fairness Audit (80% Four-Fifths Rule)...")
    fairness_df = run_subgroup_fairness_audit(preds_df, bundle["metrics"])

    f1_audit = fairness_df[fairness_df["operating_point"] == "f1_opt"]
    print(f"  Fairness Summary at F1-Optimal Operating Point (τ = {bundle['threshold']:.2f}):")
    for axis_name in ["imd_band", "highest_education", "gender", "age_band", "disability"]:
        sub = f1_audit[(f1_audit["axis"] == axis_name) & (f1_audit["subgroup"] != "Unknown") & (f1_audit["n"] >= 30)]
        min_fpr, max_fpr = float(sub["fpr"].min()), float(sub["fpr"].max())
        ratio = (min_fpr / max_fpr) if max_fpr > 0 else 1.0
        status = "PASS" if ratio >= 0.80 else "FAIL (<0.80)"
        print(
            f"    - {axis_name:18s}: FPR range [{min_fpr*100:5.1f}%, {max_fpr*100:5.1f}%] | "
            f"Gap={(max_fpr-min_fpr)*100:5.1f}pp | 4/5 Ratio={ratio:.3f} -> {status}"
        )

    # 3. Fallback Mitigation
    print("\n[3/3] Running Zero-Leakage Fairness Mitigation (IMD Deprivation)...")
    comp_df, group_tables, taus_eqfpr = run_fairness_mitigation(
        train_df, test_df, preds_df, bundle
    )
    fig_fair = OUTPUTS_DIR / "fairness_imd_and_mitigation.png"
    plot_fairness_and_mitigation(
        fairness_df, comp_df, group_tables, taus_eqfpr, float(bundle["threshold"]), fig_fair
    )
    print(f"  [Mitigation] Saved figure: {fig_fair.name}")

    print("\n  Mitigation Comparison (Held-Out Test, Known IMD Deciles):")
    for _, r in comp_df.iterrows():
        status = "PASS" if r["passes_fpr_80_rule"] else "FAIL"
        print(
            f"    {r['strategy_id']:38s} | FPR Gap={r['fpr_gap']*100:5.1f}pp | "
            f"4/5 Ratio={r['fpr_four_fifths_ratio']:.3f} ({status}) | "
            f"AUC={r['overall_roc_auc']:.4f} | F1={r['overall_f1']:.4f} | Rec={r['overall_recall']:.4f}"
        )

    # Final output artifact existence assertions
    expected_outputs = [
        OUTPUTS_DIR / "shap_feature_importance.csv",
        OUTPUTS_DIR / "shap_summary_and_groups.png",
        OUTPUTS_DIR / "shap_dependence_interactions.png",
        OUTPUTS_DIR / "shap_local_waterfalls.png",
        OUTPUTS_DIR / "fairness_audit_by_subgroup.csv",
        OUTPUTS_DIR / "fairness_mitigation_comparison.csv",
        OUTPUTS_DIR / "fairness_imd_and_mitigation.png",
    ]
    for p in expected_outputs:
        assert p.exists() and p.stat().st_size > 0, f"Expected output missing or empty: {p}"

    print("\n" + "=" * 76)
    print("Stage 3 · Part 3 completed successfully! All 7 artifacts verified.")
    print("=" * 76)


if __name__ == "__main__":
    run_part3_pipeline()
