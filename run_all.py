"""
End-to-End Reproducibility Runner — Team Fun_Society
DSA 101 Introduction to Data Science · Fall 2026 (Stage 3 Final)

Runs the complete zero-leakage Day-30 OULAD analysis pipeline top-to-bottom and
reproduces every table, metric, statistical test, 300-DPI figure, and the final
IEEE two-column paper PDF (Fun_Society_Final_Paper.pdf).

Usage:
    python run_all.py                  # Full end-to-end reproduction (~6–8 min)
    python run_all.py --verify-only    # Fast verification + paper PDF rebuild (~10 sec)
    python run_all.py --rebuild-master # Also rebuild master CSV from raw 10.6M studentVle.csv
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

EXPECTED_ARTIFACTS = [
    "splits.csv",
    "baseline_metrics.csv",
    "econometric_coefficients.csv",
    "baseline_roc_and_odds.png",
    "gbdt_metrics.csv",
    "model_comparison_table.csv",
    "best_hyperparams.json",
    "best_model.joblib",
    "shap_bundle.joblib",
    "test_predictions.csv",
    "test_predictions_all_cohort.csv",
    "roc_pr_calibration.png",
    "shap_feature_importance.csv",
    "shap_summary_and_groups.png",
    "shap_dependence_interactions.png",
    "shap_local_waterfalls.png",
    "fairness_audit_by_subgroup.csv",
    "fairness_mitigation_comparison.csv",
    "fairness_imd_and_mitigation.png",
    "paired_significance_tests.csv",
    "robustness_checks.csv",
    "ablation_study.csv",
]


def run_step(label: str, script_rel_path: str) -> None:
    script = PROJECT_ROOT / script_rel_path
    assert script.exists(), f"Missing pipeline script: {script}"
    print(f"\n{'#' * 78}")
    print(f"# {label}: {script_rel_path}")
    print(f"{'#' * 78}")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-u", str(script)], check=True, cwd=str(PROJECT_ROOT))
    print(f"--> Finished {script_rel_path} in {time.perf_counter() - t0:.1f}s")


def verify_paper_consistency() -> None:
    """Audit all output files and cross-check headline metrics reported in Fun_Society_Final_Paper.pdf."""
    print(f"\n{'=' * 78}")
    print("FINAL ARTIFACT & METRIC CONSISTENCY AUDIT")
    print(f"{'=' * 78}")

    missing = [f for f in EXPECTED_ARTIFACTS if not (OUTPUTS_DIR / f).exists() or (OUTPUTS_DIR / f).stat().st_size == 0]
    assert not missing, f"Missing or empty expected outputs: {missing}"
    print(f"  [OK] All {len(EXPECTED_ARTIFACTS)} expected output artifacts verified non-empty.")

    comp = pd.read_csv(OUTPUTS_DIR / "model_comparison_table.csv")
    act = comp[comp["cohort"] == "day30_active"].set_index("model")
    fm = pd.read_csv(OUTPUTS_DIR / "fairness_mitigation_comparison.csv").set_index("strategy_id")
    shap_imp = pd.read_csv(OUTPUTS_DIR / "shap_feature_importance.csv")
    sig = pd.read_csv(OUTPUTS_DIR / "paired_significance_tests.csv").set_index("comparison")
    rob = pd.read_csv(OUTPUTS_DIR / "robustness_checks.csv").set_index("check_id")

    lgb_auc = float(act.loc["M6_Day30_LightGBM", "test_roc_auc"])
    demo_auc = float(act.loc["M1_Demographic_Baseline", "test_roc_auc"])
    ridge_auc = float(act.loc["M2_Day30_Ridge_L2", "test_roc_auc"])
    beh_share = float(shap_imp.loc[shap_imp["feature_group"] == "Early Behavioral (Day-30)", "share_pct"].sum())
    base_gap = float(fm.loc["1_Baseline_Global_F1Opt", "fpr_gap"] * 100.0)
    rw_gap = float(fm.loc["3_Demographic_Parity_ReWeighting", "fpr_gap"] * 100.0)
    rw_f1 = float(fm.loc["3_Demographic_Parity_ReWeighting", "overall_f1"])
    temp_auc = float(rob.loc["R4_Temporal_2013_to_2014", "roc_auc"])
    p_lgb_ridge = float(sig.loc["M6_LightGBM vs M2_Day30_Ridge_L2", "p_value"])

    assert abs(lgb_auc - 0.7911) < 0.001, f"Unexpected LightGBM AUC: {lgb_auc}"
    assert abs(demo_auc - 0.6246) < 0.001, f"Unexpected Demo AUC: {demo_auc}"
    assert abs(ridge_auc - 0.7734) < 0.001, f"Unexpected Ridge AUC: {ridge_auc}"
    assert abs(beh_share - 61.0) < 0.2, f"Unexpected Behavioral SHAP share: {beh_share}"
    assert abs(base_gap - 39.2) < 0.2, f"Unexpected Baseline FPR gap: {base_gap}"
    assert abs(rw_gap - 12.3) < 0.2, f"Unexpected Re-Weighted FPR gap: {rw_gap}"
    assert p_lgb_ridge < 0.01, f"Expected significant LightGBM vs Ridge gain: p={p_lgb_ridge}"

    pdf_path = PROJECT_ROOT / "Fun_Society_Final_Paper.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 100_000, "Final paper PDF missing!"

    print(f"  [OK] M1 Demo AUC = {demo_auc:.4f} | M2 Ridge AUC = {ridge_auc:.4f} | M6 LightGBM AUC = {lgb_auc:.4f}")
    print(f"  [OK] LightGBM vs Ridge paired bootstrap p = {p_lgb_ridge:.4g}")
    print(f"  [OK] TreeSHAP Early Behavioral attribution = {beh_share:.1f}%")
    print(f"  [OK] IMD FPR Gap: {base_gap:.1f}pp -> {rw_gap:.1f}pp (Re-Weighted F1 = {rw_f1:.3f})")
    print(f"  [OK] Temporal Transfer (2013 -> 2014) LightGBM AUC = {temp_auc:.4f}")
    print(f"  [OK] Final Paper PDF verified: {pdf_path.name} ({pdf_path.stat().st_size:,} bytes)")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all DSA 101 Final Paper results.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run environment/integrity tests, rebuild paper PDF, and verify all outputs without retraining.",
    )
    parser.add_argument(
        "--rebuild-master",
        action="store_true",
        help="Rebuild data/oulad_student_master.csv from raw 10.6M studentVle.csv first.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()

    if args.rebuild_master:
        raw_vle = DATA_DIR / "Open University Learning Analytics Dataset" / "studentVle.csv"
        assert raw_vle.exists(), (
            f"Raw studentVle.csv not found at {raw_vle}. "
            "Use prebuilt data/oulad_student_master.csv (omit --rebuild-master)."
        )
        run_step("Step 0: Build Zero-Leakage OULAD Master Table", "data/build_oulad_master.py")

    run_step("Check 1: Environment, Integrity & Anti-Leakage Verification", "src/verify_env.py")

    if not args.verify_only:
        run_step("Step 1: Deterministic Student-Grouped Train/Test & 5-Fold CV Splits", "src/build_splits.py")
        run_step("Step 2: Part 1 — Regularized Econometric & Linear Baselines (M1–M4)", "src/01_econometric_baselines.py")
        run_step("Step 3: Part 2 — Optuna-Tuned Tree Ensembles & Calibration (M5–M7)", "src/02_gbdt_models.py")
        run_step("Step 4: Part 3 — Exact TreeSHAP & Subgroup Fairness Mitigation", "src/03_shap_and_fairness.py")
        run_step("Step 5: Part 4 — Significance Tests, Robustness & Systematic Ablation", "src/04_robustness_and_ablation.py")

    run_step("Step 6: Compile IEEE Two-Column Final Paper PDF", "paper/build_final_paper.py")
    verify_paper_consistency()

    print(f"\nALL STEPS SUCCEEDED in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
