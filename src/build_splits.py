"""
Deterministic Student-Grouped Train/Test Split & 5-Fold CV Builder
DSA 101 Introduction to Data Science · Team Fun_Society

Prevents student-level data leakage across enrollments (32,593 rows / 28,785 unique students)
using StratifiedGroupKFold grouped by id_student and stratified by is_at_risk.

Generates outputs/splits.csv for BOTH cohorts:
  1. day30_active (N = 27,466): students still enrolled after Day 30 (primary operational cohort)
  2. all          (N = 32,593): full OULAD dataset (for direct Checkpoint comparison)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    COHORT_COL,
    GROUP_COL,
    KEY_COLS,
    MASTER_CSV,
    N_CV_FOLDS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    SPLITS_CSV,
    TARGET_COL,
)


def _assign_group_splits(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Create an 80/20 student-grouped stratified train/test split,
    followed by a 5-fold student-grouped stratified CV split on the train set.
    """
    outer_cv = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(outer_cv.split(df, df[TARGET_COL], df[GROUP_COL]))

    split_labels = pd.Series("train", index=df.index, dtype="object")
    split_labels.iloc[test_idx] = "test"

    fold_labels = pd.Series(-1, index=df.index, dtype="int64")
    train_sub = df.iloc[train_idx]
    inner_cv = StratifiedGroupKFold(
        n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE + 1
    )
    for fold_id, (_, val_pos) in enumerate(
        inner_cv.split(train_sub, train_sub[TARGET_COL], train_sub[GROUP_COL])
    ):
        fold_labels.iloc[train_idx[val_pos]] = fold_id

    # Integrity assertions: zero student overlap between train/test and across CV folds
    train_students = set(df.iloc[train_idx][GROUP_COL])
    test_students = set(df.iloc[test_idx][GROUP_COL])
    assert train_students.isdisjoint(test_students), "Student leakage between train and test!"

    seen_val_students = set()
    for fold_id in range(N_CV_FOLDS):
        fold_students = set(df.loc[fold_labels == fold_id, GROUP_COL])
        assert seen_val_students.isdisjoint(fold_students), f"Student overlap in fold {fold_id}!"
        seen_val_students.update(fold_students)

    assert (fold_labels.iloc[train_idx] >= 0).all(), "Unassigned train rows in CV folds!"
    assert (fold_labels.iloc[test_idx] == -1).all(), "Test rows assigned to CV folds!"

    return split_labels, fold_labels


def build_splits() -> pd.DataFrame:
    master = pd.read_csv(MASTER_CSV)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Full cohort (N = 32,593)
    split_all, fold_all = _assign_group_splits(master)

    # 2. Operational Day-30 active cohort (N = 27,466)
    active_mask = master[COHORT_COL] == 1
    active_df = master.loc[active_mask]
    split_day30_sub, fold_day30_sub = _assign_group_splits(active_df)

    split_day30 = pd.Series("excluded_early_withdrawal", index=master.index, dtype="object")
    fold_day30 = pd.Series(-1, index=master.index, dtype="int64")
    split_day30.loc[active_mask] = split_day30_sub
    fold_day30.loc[active_mask] = fold_day30_sub

    splits_df = master[KEY_COLS].copy()
    splits_df["split_all"] = split_all
    splits_df["fold_all"] = fold_all
    splits_df["split_day30"] = split_day30
    splits_df["fold_day30"] = fold_day30

    splits_df.to_csv(SPLITS_CSV, index=False)

    print("=" * 64)
    print(f"Saved deterministic student-grouped splits to: {SPLITS_CSV}")
    for name, s_col, f_col, sub in [
        ("FULL COHORT (all)", "split_all", "fold_all", master),
        ("DAY-30 ACTIVE COHORT", "split_day30", "fold_day30", active_df),
    ]:
        s = splits_df.loc[sub.index, s_col]
        f = splits_df.loc[sub.index, f_col]
        tr_rate = sub.loc[s == "train", TARGET_COL].mean() * 100
        te_rate = sub.loc[s == "test", TARGET_COL].mean() * 100
        print(f"\n[{name}] N={len(sub):,} | Unique students={sub[GROUP_COL].nunique():,}")
        print(
            f"  Train: {(s == 'train').sum():,} (at-risk {tr_rate:.2f}%) | "
            f"Test: {(s == 'test').sum():,} (at-risk {te_rate:.2f}%)"
        )
        fold_sizes = [int((f == k).sum()) for k in range(N_CV_FOLDS)]
        print(f"  5-Fold CV sizes: {fold_sizes} (0 student overlap verified)")
    print("=" * 64)
    return splits_df


if __name__ == "__main__":
    build_splits()
