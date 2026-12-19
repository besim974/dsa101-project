"""
Shared Configuration, Feature Contracts & Anti-Leakage Guards
DSA 101 Introduction to Data Science · Team Fun_Society (Stage 3 Final)

Single source of truth used by all three team modules:
  - src/01_econometric_baselines.py  (M. Mansur Güney)
  - src/02_gbdt_models.py            (M. Besim Güçlü)
  - src/03_shap_and_fairness.py      (Burak Bostancı)
"""

from pathlib import Path
from typing import Iterable, Tuple
import joblib
import pandas as pd

# ------------------------------------------------------------------
# Relative Project Paths (portable across all team machines)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MASTER_CSV = DATA_DIR / "oulad_student_master.csv"
SPLITS_CSV = OUTPUTS_DIR / "splits.csv"
BEST_MODEL_PATH = OUTPUTS_DIR / "best_model.joblib"
SHAP_BUNDLE_PATH = OUTPUTS_DIR / "shap_bundle.joblib"
TEST_PREDICTIONS_CSV = OUTPUTS_DIR / "test_predictions.csv"

# ------------------------------------------------------------------
# Reproducibility & Target Contract
# ------------------------------------------------------------------
RANDOM_STATE = 42
N_CV_FOLDS = 5

KEY_COLS = ["code_module", "code_presentation", "id_student"]
GROUP_COL = "id_student"
# Positive class (1) = Fail or Withdrawn -> False Positive = wrongly flagging a passing student
TARGET_COL = "is_at_risk"
COHORT_COL = "active_at_day_30"

# Canonical ordering for socioeconomic & fairness reporting
IMD_ORDER = [
    "0-10%",
    "10-20%",
    "20-30%",
    "30-40%",
    "40-50%",
    "50-60%",
    "60-70%",
    "70-80%",
    "80-90%",
    "90-100%",
    "Unknown",
]

EDUCATION_ORDER = [
    "No Formal quals",
    "Lower Than A Level",
    "A Level or Equivalent",
    "HE Qualification",
    "Post Graduate Qualification",
]

# ------------------------------------------------------------------
# Feature Group Specifications
# ------------------------------------------------------------------
DEMOGRAPHIC_CAT_COLS = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
]

DEMOGRAPHIC_NUM_COLS = [
    "num_of_prev_attempts",
    "studied_credits",
]

COURSE_CONTEXT_CAT_COLS = [
    "code_module",
    "code_presentation",
]

COURSE_CONTEXT_NUM_COLS = [
    "module_presentation_length",
    "num_assessments_due_30d",
    "days_before_start_registered",
]

DAY30_BEHAVIORAL_NUM_COLS = [
    "clicks_pre_course",
    "active_days_pre_course",
    "clicks_first_30d",
    "clicks_days_0_14",
    "clicks_days_15_30",
    "click_trend_ratio_30d",
    "clicks_forum_30d",
    "clicks_content_30d",
    "clicks_quiz_30d",
    "clicks_homepage_30d",
    "clicks_url_30d",
    "active_days_30d",
    "last_active_day_30d",
    "clicks_per_active_day_30d",
    "has_30d_activity",
    "first_30d_avg_score",
    "first_30d_submission_delay",
    "num_submissions_30d",
    "has_30d_submission",
    "submission_rate_30d",
]

DEMOGRAPHIC_FEATURES = DEMOGRAPHIC_CAT_COLS + DEMOGRAPHIC_NUM_COLS
DAY30_ALL_CAT_COLS = DEMOGRAPHIC_CAT_COLS + COURSE_CONTEXT_CAT_COLS
DAY30_ALL_NUM_COLS = (
    DEMOGRAPHIC_NUM_COLS + COURSE_CONTEXT_NUM_COLS + DAY30_BEHAVIORAL_NUM_COLS
)
DAY30_ALL_FEATURES = DAY30_ALL_CAT_COLS + DAY30_ALL_NUM_COLS

# Columns strictly FORBIDDEN as model features (full-term, post-Day-30, targets, or IDs)
LEAKAGE_AND_FORBIDDEN_COLS = {
    "id_student",
    "total_clicks",
    "clicks_after_30d",
    "clicks_forum",
    "clicks_content",
    "clicks_quiz",
    "clicks_homepage",
    "clicks_url",
    "active_days_count",
    "mean_score",
    "weighted_mean_score",
    "num_assessments_submitted",
    "avg_submission_delay",
    "mean_tma_score",
    "mean_cma_score",
    "exam_score",
    "date_unregistration",
    "has_unregistered",
    "unregistered_before_start",
    "active_at_day_30",
    "final_result",
    "is_passed",
    "is_at_risk",
    "is_withdrawn",
    "split_all",
    "fold_all",
    "split_day30",
    "fold_day30",
}


def assert_no_leakage(feature_cols: Iterable[str]) -> None:
    """Raise ValueError if any forbidden or post-Day-30 column is passed as a model feature."""
    bad = sorted(set(feature_cols).intersection(LEAKAGE_AND_FORBIDDEN_COLS))
    if bad:
        raise ValueError(
            f"DATA LEAKAGE DETECTED! Forbidden columns in feature set: {bad}"
        )


def load_master_with_splits(
    cohort: str = "day30_active",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load master dataset merged with deterministic student-grouped train/test & CV splits.

    Parameters
    ----------
    cohort : {'day30_active', 'all'}
        - 'day30_active': realistic operational Day-30 cohort (students still enrolled at Day 30, N=27,466)
        - 'all': full OULAD enrollment table (N=32,593) for direct comparison with Checkpoint

    Returns
    -------
    (train_df, test_df) where train_df contains a 'cv_fold' column (0..4).
    """
    if cohort not in {"day30_active", "all"}:
        raise ValueError("cohort must be 'day30_active' or 'all'")

    master = pd.read_csv(MASTER_CSV)
    splits = pd.read_csv(SPLITS_CSV)
    df = master.merge(splits, on=KEY_COLS, how="inner", validate="one_to_one")

    if cohort == "day30_active":
        df = df[df[COHORT_COL] == 1].copy()
        split_col, fold_col = "split_day30", "fold_day30"
    else:
        split_col, fold_col = "split_all", "fold_all"

    train_df = df[df[split_col] == "train"].copy()
    test_df = df[df[split_col] == "test"].copy()
    train_df["cv_fold"] = train_df[fold_col].astype(int)
    test_df["cv_fold"] = -1
    return train_df, test_df


def save_model_bundle(
    pipeline,
    preprocessor,
    estimator,
    feature_names: list[str],
    raw_feature_cols: list[str],
    threshold: float,
    cohort: str,
    model_name: str,
    metrics: dict,
    path: Path = SHAP_BUNDLE_PATH,
) -> Path:
    """
    Standardized model + preprocessor bundle for Besim -> Burak (TreeSHAP & Fairness) handoff.
    Stores both the full sklearn Pipeline and the unpacked (preprocessor, estimator, feature_names)
    so shap.TreeExplainer works directly without Pipeline-unwrapping issues.
    """
    assert_no_leakage(raw_feature_cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_name": model_name,
        "cohort": cohort,
        "target_col": TARGET_COL,
        "threshold": float(threshold),
        "raw_feature_cols": list(raw_feature_cols),
        "feature_names": list(feature_names),
        "pipeline": pipeline,
        "preprocessor": preprocessor,
        "estimator": estimator,
        "metrics": metrics,
    }
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: Path = SHAP_BUNDLE_PATH) -> dict:
    """Load standardized model bundle saved by save_model_bundle."""
    return joblib.load(path)
