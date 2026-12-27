"""
Stage 3 · Part 4: Statistical Effect-Size Tests, Robustness Checks & Systematic Ablation
DSA 101 Introduction to Data Science · Team Fun_Society

Reproduces all paired bootstrap significance tests, multi-seed / temporal / cohort
robustness checks, and systematic feature & method ablations reported in the Final Paper.

Inputs:
  - data/oulad_student_master.csv
  - outputs/splits.csv
  - outputs/best_hyperparams.json
  - outputs/model_comparison_table.csv
  - outputs/test_predictions.csv
  - outputs/fairness_mitigation_comparison.csv

Outputs:
  - outputs/paired_significance_tests.csv
  - outputs/robustness_checks.csv
  - outputs/ablation_study.csv
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from importlib.machinery import SourceFileLoader
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    COHORT_COL,
    COURSE_CONTEXT_CAT_COLS,
    COURSE_CONTEXT_NUM_COLS,
    DAY30_ALL_CAT_COLS,
    DAY30_ALL_FEATURES,
    DAY30_ALL_NUM_COLS,
    DAY30_BEHAVIORAL_NUM_COLS,
    DEMOGRAPHIC_CAT_COLS,
    DEMOGRAPHIC_NUM_COLS,
    GROUP_COL,
    MASTER_CSV,
    N_CV_FOLDS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_PREDICTIONS_CSV,
    assert_no_leakage,
    load_master_with_splits,
)

N_JOBS = min(4, os.cpu_count() or 4)
BEST_HYPERPARAMS_JSON = OUTPUTS_DIR / "best_hyperparams.json"

ASSESSMENT_30D_COLS = [
    "first_30d_avg_score",
    "first_30d_submission_delay",
    "num_submissions_30d",
    "has_30d_submission",
    "submission_rate_30d",
]
VLE_30D_COLS = [c for c in DAY30_BEHAVIORAL_NUM_COLS if c not in ASSESSMENT_30D_COLS]


def build_gbdt_pre(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        transformers.append(("num", "passthrough", list(num_cols)))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
            ]
        )
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def bootstrap_auc_ci(
    y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 1000, seed: int = RANDOM_STATE
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        aucs[i] = roc_auc_score(y_true[idx], y_prob[idx])
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def paired_bootstrap_auc_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict:
    """Paired bootstrap test for delta AUC = AUC(A) - AUC(B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    obs_a = float(roc_auc_score(y_true, prob_a))
    obs_b = float(roc_auc_score(y_true, prob_b))
    obs_diff = obs_a - obs_b

    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = roc_auc_score(y_true[idx], prob_a[idx]) - roc_auc_score(y_true[idx], prob_b[idx])

    ci_lo, ci_hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value under shift-to-null
    centered = diffs - obs_diff
    p_val = float((np.sum(np.abs(centered) >= abs(obs_diff)) + 1) / (n_boot + 1))
    return {
        "auc_a": obs_a,
        "auc_b": obs_b,
        "delta_auc": obs_diff,
        "ci_low_95": ci_lo,
        "ci_high_95": ci_hi,
        "p_value": p_val,
    }


def load_best_lgbm_params() -> dict:
    with open(BEST_HYPERPARAMS_JSON, "r", encoding="utf-8") as f:
        hp = json.load(f)
    return dict(hp["day30_active__M6_Day30_LightGBM"])


def fit_eval_lgbm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    lgb_params: dict,
    seed: int = RANDOM_STATE,
) -> tuple[dict, np.ndarray]:
    assert_no_leakage(cat_cols + num_cols)
    pre = build_gbdt_pre(cat_cols, num_cols)
    clf = lgb.LGBMClassifier(
        **lgb_params,
        objective="binary",
        subsample_freq=1,
        random_state=seed,
        n_jobs=N_JOBS,
        verbose=-1,
    )
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    y_tr = train_df[TARGET_COL].to_numpy()
    y_te = test_df[TARGET_COL].to_numpy()
    pipe.fit(train_df[cat_cols + num_cols], y_tr)
    prob = pipe.predict_proba(test_df[cat_cols + num_cols])[:, 1]
    ci_lo, ci_hi = bootstrap_auc_ci(y_te, prob, n_boot=1000, seed=RANDOM_STATE)
    return {
        "n_train": len(train_df),
        "n_test": len(test_df),
        "test_roc_auc": float(roc_auc_score(y_te, prob)),
        "test_roc_auc_ci_low": ci_lo,
        "test_roc_auc_ci_high": ci_hi,
        "test_pr_auc": float(average_precision_score(y_te, prob)),
        "test_brier": float(brier_score_loss(y_te, prob)),
    }, prob


def run_all_checks() -> None:
    print("=" * 76)
    print("Stage 3 · Part 4: Significance Tests, Robustness & Systematic Ablation")
    print("=" * 76)

    train_df, test_df = load_master_with_splits("day30_active")
    y_test = test_df[TARGET_COL].to_numpy()
    preds_df = pd.read_csv(TEST_PREDICTIONS_CSV)
    lgb_params = load_best_lgbm_params()

    # Load Part 1 reference probabilities for M1 (Demographic Baseline) and M2 (Day-30 Ridge L2)
    mod1 = SourceFileLoader(
        "part1_baselines", str(PROJECT_ROOT / "src" / "01_econometric_baselines.py")
    ).load_module()
    y_tr = train_df[TARGET_COL].to_numpy()

    ref_probs = {}
    for name, c_cols, n_cols, c_val in [
        ("M1_Demographic_Baseline", DEMOGRAPHIC_CAT_COLS, DEMOGRAPHIC_NUM_COLS, 10.0),
        ("M2_Day30_Ridge_L2", DAY30_ALL_CAT_COLS, DAY30_ALL_NUM_COLS, 3.0),
    ]:
        pre = mod1.build_preprocessor(c_cols, n_cols, include_interactions=False)
        clf = mod1.make_logistic_regression(C=c_val, l1_ratio=0.0)
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(train_df[c_cols + n_cols], y_tr)
        ref_probs[name] = pipe.predict_proba(test_df[c_cols + n_cols])[:, 1]

    prob_lgb = preds_df["prob_lgbm"].to_numpy()
    prob_xgb = preds_df["prob_xgb"].to_numpy()
    prob_rf = preds_df["prob_rf"].to_numpy()

    # ------------------------------------------------------------------
    # 1. Paired Bootstrap Significance Tests for Key Effect Sizes
    # ------------------------------------------------------------------
    print("\n[1/3] Paired Bootstrap Significance Tests (N_boot = 1,000)...")
    comparisons = [
        ("M6_LightGBM vs M1_Demographic_Baseline", prob_lgb, ref_probs["M1_Demographic_Baseline"]),
        ("M2_Day30_Ridge_L2 vs M1_Demographic_Baseline", ref_probs["M2_Day30_Ridge_L2"], ref_probs["M1_Demographic_Baseline"]),
        ("M6_LightGBM vs M2_Day30_Ridge_L2", prob_lgb, ref_probs["M2_Day30_Ridge_L2"]),
        ("M6_LightGBM vs M5_Day30_RandomForest", prob_lgb, prob_rf),
        ("M6_LightGBM vs M7_Day30_XGBoost", prob_lgb, prob_xgb),
    ]
    sig_rows = []
    for label, pa, pb in comparisons:
        res = paired_bootstrap_auc_diff(y_test, pa, pb, n_boot=1000, seed=RANDOM_STATE)
        res["comparison"] = label
        sig_rows.append(res)
        print(
            f"  {label:44s} | ΔAUC={res['delta_auc']:+.4f} "
            f"[{res['ci_low_95']:+.4f}, {res['ci_high_95']:+.4f}] | p={res['p_value']:.4g}"
        )
    sig_df = pd.DataFrame(sig_rows)[
        ["comparison", "auc_a", "auc_b", "delta_auc", "ci_low_95", "ci_high_95", "p_value"]
    ]
    sig_df.to_csv(OUTPUTS_DIR / "paired_significance_tests.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Robustness Checks
    # ------------------------------------------------------------------
    print("\n[2/3] Running Robustness Checks...")
    rob_rows = []

    # Check A: Multi-seed stability (5 independent seeds on day30_active)
    seeds = [42, 100, 202, 303, 404]
    seed_aucs, seed_prs, seed_briers = [], [], []
    for sd in seeds:
        res_s, _ = fit_eval_lgbm(train_df, test_df, DAY30_ALL_CAT_COLS, DAY30_ALL_NUM_COLS, lgb_params, seed=sd)
        seed_aucs.append(res_s["test_roc_auc"])
        seed_prs.append(res_s["test_pr_auc"])
        seed_briers.append(res_s["test_brier"])
    print(
        f"  [Check 1 · Multi-Seed (5 seeds)] AUC={np.mean(seed_aucs):.4f} ± {np.std(seed_aucs):.5f} "
        f"(range [{np.min(seed_aucs):.4f}, {np.max(seed_aucs):.4f}])"
    )
    rob_rows.append(
        {
            "check_id": "R1_MultiSeed_5Seeds",
            "description": "Tuned LightGBM retrained across 5 random seeds (42, 100, 202, 303, 404)",
            "n_eval": len(test_df),
            "roc_auc": float(np.mean(seed_aucs)),
            "roc_auc_spread": float(np.std(seed_aucs)),
            "roc_auc_min": float(np.min(seed_aucs)),
            "roc_auc_max": float(np.max(seed_aucs)),
            "pr_auc": float(np.mean(seed_prs)),
            "brier": float(np.mean(seed_briers)),
        }
    )

    # Check B: 5-Fold Student-Grouped CV Fold Stability (from model_comparison_table.csv)
    comp = pd.read_csv(OUTPUTS_DIR / "model_comparison_table.csv")
    lgb_cv_row = comp[(comp["cohort"] == "day30_active") & (comp["model"] == "M6_Day30_LightGBM")].iloc[0]
    rob_rows.append(
        {
            "check_id": "R2_StudentGrouped_5FoldCV",
            "description": "5-fold student-grouped CV across unseen student cohorts (train N=21,973)",
            "n_eval": int(lgb_cv_row["n_train"]),
            "roc_auc": float(lgb_cv_row["cv_roc_auc_mean"]),
            "roc_auc_spread": float(lgb_cv_row["cv_roc_auc_std"]),
            "roc_auc_min": np.nan,
            "roc_auc_max": np.nan,
            "pr_auc": float(lgb_cv_row["cv_pr_auc_mean"]),
            "brier": float(lgb_cv_row["cv_brier_mean"]),
        }
    )
    print(
        f"  [Check 2 · 5-Fold Grouped CV]    AUC={lgb_cv_row['cv_roc_auc_mean']:.4f} ± {lgb_cv_row['cv_roc_auc_std']:.4f}"
    )

    # Check C: Full-Cohort Sensitivity (including early Day<=30 withdrawals, N=32,593)
    lgb_all_row = comp[(comp["cohort"] == "all") & (comp["model"] == "M6_Day30_LightGBM")].iloc[0]
    rob_rows.append(
        {
            "check_id": "R3_FullCohort_AllEnrollments",
            "description": "Including pre-Day-30 withdrawals (all cohort, test N=6,519); model rank unchanged",
            "n_eval": int(lgb_all_row["n_test"]),
            "roc_auc": float(lgb_all_row["test_roc_auc"]),
            "roc_auc_spread": np.nan,
            "roc_auc_min": float(lgb_all_row["test_roc_auc_ci_low"]),
            "roc_auc_max": float(lgb_all_row["test_roc_auc_ci_high"]),
            "pr_auc": float(lgb_all_row["test_pr_auc"]),
            "brier": float(lgb_all_row["test_brier_score"]),
        }
    )
    print(
        f"  [Check 3 · Full Cohort (all)]    AUC={lgb_all_row['test_roc_auc']:.4f} "
        f"[{lgb_all_row['test_roc_auc_ci_low']:.4f}, {lgb_all_row['test_roc_auc_ci_high']:.4f}]"
    )

    # Check D: Strict Forward Temporal Split (Train: 2013B+2013J -> Test: 2014B+2014J, zero student overlap)
    master = pd.read_csv(MASTER_CSV)
    act_master = master[master[COHORT_COL] == 1].copy()
    tr_2013 = act_master[act_master["code_presentation"].isin(["2013B", "2013J"])].copy()
    te_2014_raw = act_master[act_master["code_presentation"].isin(["2014B", "2014J"])].copy()
    # Exclude repeat students who already appeared in 2013 to enforce zero student leakage
    tr_students = set(tr_2013[GROUP_COL])
    te_2014 = te_2014_raw[~te_2014_raw[GROUP_COL].isin(tr_students)].copy()

    # Drop code_presentation from temporal transfer so model generalizes across unseen semesters
    temp_cat = [c for c in DAY30_ALL_CAT_COLS if c != "code_presentation"]
    res_temp_lgb, prob_temp_lgb = fit_eval_lgbm(tr_2013, te_2014, temp_cat, DAY30_ALL_NUM_COLS, lgb_params)
    # Also demographic baseline on exact same temporal split
    pre_d = mod1.build_preprocessor(DEMOGRAPHIC_CAT_COLS, DEMOGRAPHIC_NUM_COLS, include_interactions=False)
    clf_d = mod1.make_logistic_regression(C=10.0, l1_ratio=0.0)
    pipe_d = Pipeline([("pre", pre_d), ("clf", clf_d)])
    pipe_d.fit(tr_2013[DEMOGRAPHIC_CAT_COLS + DEMOGRAPHIC_NUM_COLS], tr_2013[TARGET_COL].to_numpy())
    prob_temp_demo = pipe_d.predict_proba(te_2014[DEMOGRAPHIC_CAT_COLS + DEMOGRAPHIC_NUM_COLS])[:, 1]
    demo_temp_auc = float(roc_auc_score(te_2014[TARGET_COL].to_numpy(), prob_temp_demo))

    print(
        f"  [Check 4 · Temporal 2013->2014]  Train={len(tr_2013):,} -> Unseen 2014 Test={len(te_2014):,} | "
        f"LightGBM AUC={res_temp_lgb['test_roc_auc']:.4f} [{res_temp_lgb['test_roc_auc_ci_low']:.4f}, "
        f"{res_temp_lgb['test_roc_auc_ci_high']:.4f}] vs Demo AUC={demo_temp_auc:.4f}"
    )
    rob_rows.append(
        {
            "check_id": "R4_Temporal_2013_to_2014",
            "description": f"Forward temporal split: train 2013B/J (N={len(tr_2013):,}) -> unseen 2014B/J students (N={len(te_2014):,}); Demo AUC={demo_temp_auc:.4f}",
            "n_eval": len(te_2014),
            "roc_auc": res_temp_lgb["test_roc_auc"],
            "roc_auc_spread": res_temp_lgb["test_roc_auc"] - demo_temp_auc,
            "roc_auc_min": res_temp_lgb["test_roc_auc_ci_low"],
            "roc_auc_max": res_temp_lgb["test_roc_auc_ci_high"],
            "pr_auc": res_temp_lgb["test_pr_auc"],
            "brier": res_temp_lgb["test_brier"],
        }
    )

    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(OUTPUTS_DIR / "robustness_checks.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Systematic Ablation Study (Held-Out Day-30 Active Test N=5,493)
    # ------------------------------------------------------------------
    print("\n[3/3] Running Systematic Ablation Study (Day-30 Active Test N=5,493)...")
    full_auc = float(roc_auc_score(y_test, prob_lgb))
    full_ci_lo, full_ci_hi = bootstrap_auc_ci(y_test, prob_lgb, n_boot=1000, seed=RANDOM_STATE)
    full_pr = float(average_precision_score(y_test, prob_lgb))
    full_brier = float(brier_score_loss(y_test, prob_lgb))

    ablation_specs = [
        ("A1_Minus_Early_Assessments", "Remove Day-30 assessment scores, delays & submission rates", DAY30_ALL_CAT_COLS, DEMOGRAPHIC_NUM_COLS + COURSE_CONTEXT_NUM_COLS + VLE_30D_COLS),
        ("A2_Minus_VLE_Clickstream", "Remove Day-30 VLE clickstream & active-day recency features", DAY30_ALL_CAT_COLS, DEMOGRAPHIC_NUM_COLS + COURSE_CONTEXT_NUM_COLS + ASSESSMENT_30D_COLS),
        ("A3_Minus_All_Behavior_KeepContext", "Remove all 20 Day-30 behavioral features (Demographics + Context only)", DAY30_ALL_CAT_COLS, DEMOGRAPHIC_NUM_COLS + COURSE_CONTEXT_NUM_COLS),
        ("A4_Demographics_Only_LightGBM", "Demographics only (LightGBM, no context & no Day-30 behavior)", DEMOGRAPHIC_CAT_COLS, DEMOGRAPHIC_NUM_COLS),
    ]

    abl_rows = [
        {
            "ablation_id": "A0_Full_Day30_LightGBM",
            "variant": "Full System (M6 Optuna-Tuned LightGBM, 33 features)",
            "n_raw_features": len(DAY30_ALL_FEATURES),
            "test_roc_auc": full_auc,
            "ci_low_95": full_ci_lo,
            "ci_high_95": full_ci_hi,
            "delta_vs_full": 0.0,
            "p_value_vs_full": 1.0,
            "test_pr_auc": full_pr,
            "test_brier": full_brier,
        }
    ]

    # Add linear ablation (- Boosting: M2_Day30_Ridge_L2)
    ridge_sig = paired_bootstrap_auc_diff(y_test, ref_probs["M2_Day30_Ridge_L2"], prob_lgb, n_boot=1000, seed=RANDOM_STATE)
    ridge_ci_lo, ridge_ci_hi = bootstrap_auc_ci(y_test, ref_probs["M2_Day30_Ridge_L2"], n_boot=1000, seed=RANDOM_STATE)
    abl_rows.append(
        {
            "ablation_id": "A5_Minus_Boosting_RidgeL2",
            "variant": "Replace LightGBM with Course Linear Baseline (M2 Ridge L2, 33 features)",
            "n_raw_features": len(DAY30_ALL_FEATURES),
            "test_roc_auc": ridge_sig["auc_a"],
            "ci_low_95": ridge_ci_lo,
            "ci_high_95": ridge_ci_hi,
            "delta_vs_full": ridge_sig["delta_auc"],
            "p_value_vs_full": ridge_sig["p_value"],
            "test_pr_auc": float(average_precision_score(y_test, ref_probs["M2_Day30_Ridge_L2"])),
            "test_brier": float(brier_score_loss(y_test, ref_probs["M2_Day30_Ridge_L2"])),
        }
    )

    for abl_id, desc, c_cols, n_cols in ablation_specs:
        res_a, prob_a = fit_eval_lgbm(train_df, test_df, c_cols, n_cols, lgb_params, seed=RANDOM_STATE)
        diff_a = paired_bootstrap_auc_diff(y_test, prob_a, prob_lgb, n_boot=1000, seed=RANDOM_STATE)
        abl_rows.append(
            {
                "ablation_id": abl_id,
                "variant": desc,
                "n_raw_features": len(c_cols) + len(n_cols),
                "test_roc_auc": res_a["test_roc_auc"],
                "ci_low_95": res_a["test_roc_auc_ci_low"],
                "ci_high_95": res_a["test_roc_auc_ci_high"],
                "delta_vs_full": diff_a["delta_auc"],
                "p_value_vs_full": diff_a["p_value"],
                "test_pr_auc": res_a["test_pr_auc"],
                "test_brier": res_a["test_brier"],
            }
        )

    # Also include M1 Demographic Linear Baseline for complete end-to-end reference
    demo_sig = paired_bootstrap_auc_diff(y_test, ref_probs["M1_Demographic_Baseline"], prob_lgb, n_boot=1000, seed=RANDOM_STATE)
    demo_ci_lo, demo_ci_hi = bootstrap_auc_ci(y_test, ref_probs["M1_Demographic_Baseline"], n_boot=1000, seed=RANDOM_STATE)
    abl_rows.append(
        {
            "ablation_id": "A6_Demographics_Only_Linear",
            "variant": "Demographics-Only Linear Baseline (M1, 8 features)",
            "n_raw_features": len(DEMOGRAPHIC_CAT_COLS) + len(DEMOGRAPHIC_NUM_COLS),
            "test_roc_auc": demo_sig["auc_a"],
            "ci_low_95": demo_ci_lo,
            "ci_high_95": demo_ci_hi,
            "delta_vs_full": demo_sig["delta_auc"],
            "p_value_vs_full": demo_sig["p_value"],
            "test_pr_auc": float(average_precision_score(y_test, ref_probs["M1_Demographic_Baseline"])),
            "test_brier": float(brier_score_loss(y_test, ref_probs["M1_Demographic_Baseline"])),
        }
    )

    abl_df = pd.DataFrame(abl_rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    for _, r in abl_df.iterrows():
        print(
            f"  {r['ablation_id']:34s} | AUC={r['test_roc_auc']:.4f} "
            f"(Δ={r['delta_vs_full']:+.4f}, p={r['p_value_vs_full']:.4g}) | "
            f"PR-AUC={r['test_pr_auc']:.4f} | Brier={r['test_brier']:.4f}"
        )
    abl_df.to_csv(OUTPUTS_DIR / "ablation_study.csv", index=False)

    print("\n" + "=" * 76)
    print("Part 4 completed! Saved paired_significance_tests.csv, robustness_checks.csv, ablation_study.csv")
    print("=" * 76)


if __name__ == "__main__":
    run_all_checks()
