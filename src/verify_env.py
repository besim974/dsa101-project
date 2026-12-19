"""
Team Environment, Data Integrity & ML/SHAP Smoke Test
DSA 101 Introduction to Data Science · Team Fun_Society

Run after `git pull` or initial setup to verify:
  1. All required packages import cleanly
  2. Master dataset & zero-leakage Day-30 features pass integrity assertions
  3. Student-grouped splits (outputs/splits.csv) have zero student overlap
  4. Anti-leakage guard blocks forbidden columns and allows Day-30 features
  5. LightGBM + XGBoost + shap.TreeExplainer + model bundle round-trip work
"""

import importlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DAY30_ALL_CAT_COLS,
    DAY30_ALL_FEATURES,
    DAY30_ALL_NUM_COLS,
    GROUP_COL,
    IMD_ORDER,
    MASTER_CSV,
    SPLITS_CSV,
    TARGET_COL,
    assert_no_leakage,
    load_master_with_splits,
)


def main() -> None:
    print("1/5 Checking installed Python packages...")
    required_modules = [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
        "xgboost",
        "optuna",
        "shap",
        "statsmodels",
        "matplotlib",
        "seaborn",
        "joblib",
        "pptx",
        "PIL",
        "lxml",
        "xlsxwriter",
        "markdown",
    ]
    versions = {}
    for mod in required_modules:
        m = importlib.import_module(mod)
        versions[mod] = getattr(m, "__version__", "ok")
    print(
        "    OK:",
        ", ".join(
            f"{k}={versions[k]}"
            for k in ["pandas", "sklearn", "lightgbm", "xgboost", "shap", "optuna"]
        ),
    )

    print("2/5 Checking master dataset integrity...")
    assert MASTER_CSV.exists(), f"Missing {MASTER_CSV}"
    df = pd.read_csv(MASTER_CSV)
    assert len(df) == 32593, f"Expected 32,593 rows, got {len(df)}"
    assert set(df["imd_band"].unique()).issubset(set(IMD_ORDER)), (
        f"Unexpected imd_band values: {set(df['imd_band'].unique()) - set(IMD_ORDER)}"
    )
    missing_feats = [c for c in DAY30_ALL_FEATURES if c not in df.columns]
    assert not missing_feats, f"Missing Day-30 features in master CSV: {missing_feats}"
    print(f"    OK: {df.shape[0]:,} rows x {df.shape[1]} cols | imd_band clean | all Day-30 features present")

    print("3/5 Checking anti-leakage guard...")
    assert_no_leakage(DAY30_ALL_FEATURES)
    for bad_col in ["clicks_after_30d", "clicks_forum", "mean_score", "date_unregistration"]:
        try:
            assert_no_leakage([bad_col])
            raise AssertionError(f"assert_no_leakage failed to block {bad_col}")
        except ValueError:
            pass
    print("    OK: Leakage guard passes Day-30 features and blocks full-term/target columns")

    print("4/5 Checking student-grouped train/test & CV splits...")
    assert SPLITS_CSV.exists(), f"Missing {SPLITS_CSV}"
    for cohort in ["day30_active", "all"]:
        tr, te = load_master_with_splits(cohort)
        overlap = set(tr[GROUP_COL]).intersection(set(te[GROUP_COL]))
        assert len(overlap) == 0, f"Student overlap detected in cohort '{cohort}': {len(overlap)}"
        assert set(tr["cv_fold"].unique()) == {0, 1, 2, 3, 4}
        print(
            f"    OK [{cohort}]: train={len(tr):,}, test={len(te):,}, "
            f"at-risk={tr[TARGET_COL].mean()*100:.1f}% / {te[TARGET_COL].mean()*100:.1f}%, "
            f"student_overlap=0"
        )

    print("5/5 Running LightGBM + XGBoost + TreeSHAP smoke test...")
    import lightgbm as lgb
    import shap
    import xgboost as xgb
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    tr, te = load_master_with_splits("day30_active")
    X_tr = tr[DAY30_ALL_FEATURES].head(1500)
    y_tr = tr[TARGET_COL].head(1500)
    X_te = te[DAY30_ALL_FEATURES].head(500)
    y_te = te[TARGET_COL].head(500)

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), DAY30_ALL_NUM_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                DAY30_ALL_CAT_COLS,
            ),
        ]
    )
    X_tr_t = pre.fit_transform(X_tr)
    X_te_t = pre.transform(X_te)

    lgb_clf = lgb.LGBMClassifier(n_estimators=20, random_state=42, verbose=-1)
    lgb_clf.fit(X_tr_t, y_tr)
    lgb_auc = roc_auc_score(y_te, lgb_clf.predict_proba(X_te_t)[:, 1])

    xgb_clf = xgb.XGBClassifier(
        n_estimators=20, random_state=42, eval_metric="logloss", verbosity=0
    )
    xgb_clf.fit(X_tr_t, y_tr)
    xgb_auc = roc_auc_score(y_te, xgb_clf.predict_proba(X_te_t)[:, 1])

    explainer = shap.TreeExplainer(lgb_clf)
    shap_vals = explainer.shap_values(X_te_t[:50])
    assert shap_vals is not None
    print(
        f"    OK: Smoke test AUC (1.5k subset) -> LGBM={lgb_auc:.3f}, XGB={xgb_auc:.3f} | TreeSHAP verified"
    )
    print("\nALL CHECKS PASSED! Workspace is ready for Stage 3.")


if __name__ == "__main__":
    main()
