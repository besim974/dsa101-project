"""
OULAD Dataset Aggregator & Zero-Leakage Day-30 Feature Engineering Pipeline
DSA 101 Introduction to Data Science · Fall 2026 (Stage 2 -> Stage 3 Final)

Merges 7 relational OULAD tables (10.6M VLE logs, 173k+ assessments, 32,593 enrollments)
into a clean student-module master dataset containing:
  1. Legacy full-term descriptive columns (kept for Checkpoint reproducibility)
  2. Strictly zero-leakage Day-30 & pre-course features (date <= 30, date_submitted <= 30, is_banked == 0)
  3. Cleaned demographic fields (imd_band standardized: '10-20' -> '10-20%', NaN -> 'Unknown')
  4. Explicit target (is_at_risk) and cohort flags (active_at_day_30, unregistered_before_start)
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd


def run_pipeline() -> pd.DataFrame:
    start_time = time.time()
    data_dir = Path(__file__).resolve().parent
    folder = data_dir / "Open University Learning Analytics Dataset"
    out_file = data_dir / "oulad_student_master.csv"

    print(f"Loading data from: {folder}")

    # ------------------------------------------------------------------
    # 1. Load VLE metadata
    # ------------------------------------------------------------------
    print("1/5 Processing VLE metadata...")
    vle = pd.read_csv(folder / "vle.csv")
    vle_type_map = dict(zip(vle["id_site"], vle["activity_type"]))

    # ------------------------------------------------------------------
    # 2. Process studentVle.csv (10.6M rows)
    # ------------------------------------------------------------------
    print("2/5 Reading and aggregating studentVle.csv (10.6M rows)...")
    t_vle = time.time()
    vle_df = pd.read_csv(
        folder / "studentVle.csv",
        dtype={
            "code_module": "category",
            "code_presentation": "category",
            "id_student": "int64",
            "id_site": "int64",
            "date": "float32",
            "sum_click": "int32",
        },
    )
    print(f"Loaded studentVle in {time.time() - t_vle:.2f}s ({len(vle_df):,} rows)")

    act_series = vle_df["id_site"].map(vle_type_map)
    clicks = vle_df["sum_click"].to_numpy()
    dates = vle_df["date"].to_numpy()

    is_pre = dates < 0
    is_0_14 = (dates >= 0) & (dates <= 14)
    is_15_30 = (dates >= 15) & (dates <= 30)
    is_0_30 = (dates >= 0) & (dates <= 30)
    is_after_30 = dates > 30

    is_forum = (act_series == "forumng").to_numpy()
    is_content = act_series.isin(["oucontent", "resource", "subpage", "page"]).to_numpy()
    is_quiz = act_series.isin(["quiz", "externalquiz"]).to_numpy()
    is_homepage = (act_series == "homepage").to_numpy()
    is_url = (act_series == "url").to_numpy()

    # Temporal click partitions
    vle_df["clicks_pre_course"] = np.where(is_pre, clicks, 0)
    vle_df["clicks_first_30d"] = np.where(is_0_30, clicks, 0)
    vle_df["clicks_after_30d"] = np.where(is_after_30, clicks, 0)
    vle_df["clicks_days_0_14"] = np.where(is_0_14, clicks, 0)
    vle_df["clicks_days_15_30"] = np.where(is_15_30, clicks, 0)

    # Full-term activity totals (DESCRIPTIVE ONLY — leakage if used in Day-30 models)
    vle_df["clicks_forum"] = np.where(is_forum, clicks, 0)
    vle_df["clicks_content"] = np.where(is_content, clicks, 0)
    vle_df["clicks_quiz"] = np.where(is_quiz, clicks, 0)
    vle_df["clicks_homepage"] = np.where(is_homepage, clicks, 0)
    vle_df["clicks_url"] = np.where(is_url, clicks, 0)

    # Strictly Day-30 (0 <= date <= 30) activity totals (ZERO LEAKAGE)
    vle_df["clicks_forum_30d"] = np.where(is_0_30 & is_forum, clicks, 0)
    vle_df["clicks_content_30d"] = np.where(is_0_30 & is_content, clicks, 0)
    vle_df["clicks_quiz_30d"] = np.where(is_0_30 & is_quiz, clicks, 0)
    vle_df["clicks_homepage_30d"] = np.where(is_0_30 & is_homepage, clicks, 0)
    vle_df["clicks_url_30d"] = np.where(is_0_30 & is_url, clicks, 0)

    group_keys = ["code_module", "code_presentation", "id_student"]

    print("Aggregating full-term & Day-30 VLE features...")
    vle_agg = (
        vle_df.groupby(group_keys, observed=True)
        .agg(
            total_clicks=("sum_click", "sum"),
            clicks_pre_course=("clicks_pre_course", "sum"),
            clicks_first_30d=("clicks_first_30d", "sum"),
            clicks_after_30d=("clicks_after_30d", "sum"),
            clicks_days_0_14=("clicks_days_0_14", "sum"),
            clicks_days_15_30=("clicks_days_15_30", "sum"),
            clicks_forum=("clicks_forum", "sum"),
            clicks_content=("clicks_content", "sum"),
            clicks_quiz=("clicks_quiz", "sum"),
            clicks_homepage=("clicks_homepage", "sum"),
            clicks_url=("clicks_url", "sum"),
            clicks_forum_30d=("clicks_forum_30d", "sum"),
            clicks_content_30d=("clicks_content_30d", "sum"),
            clicks_quiz_30d=("clicks_quiz_30d", "sum"),
            clicks_homepage_30d=("clicks_homepage_30d", "sum"),
            clicks_url_30d=("clicks_url_30d", "sum"),
            active_days_count=("date", "nunique"),
        )
        .reset_index()
    )

    # Strictly Day-30 active days & recency (0 <= date <= 30)
    vle_30d_days = (
        vle_df.loc[is_0_30, group_keys + ["date"]]
        .groupby(group_keys, observed=True)
        .agg(
            active_days_30d=("date", "nunique"),
            last_active_day_30d=("date", "max"),
        )
        .reset_index()
    )

    # Pre-course active days (date < 0)
    vle_pre_days = (
        vle_df.loc[is_pre, group_keys + ["date"]]
        .groupby(group_keys, observed=True)
        .agg(active_days_pre_course=("date", "nunique"))
        .reset_index()
    )

    vle_agg = vle_agg.merge(vle_30d_days, on=group_keys, how="left")
    vle_agg = vle_agg.merge(vle_pre_days, on=group_keys, how="left")
    print(f"VLE aggregation finished: {len(vle_agg):,} student-module records.")

    del vle_df, act_series, vle_30d_days, vle_pre_days

    # ------------------------------------------------------------------
    # 3. Process Assessments & Student Assessments
    # ------------------------------------------------------------------
    print("3/5 Processing full-term and Day-30 assessment submissions...")
    assess = pd.read_csv(folder / "assessments.csv")
    st_assess = pd.read_csv(folder / "studentAssessment.csv")

    # Structural course-level feature: how many non-Exam assessments are due by Day 30?
    due_30d = (
        assess.loc[
            assess["date"].notna()
            & (assess["date"] <= 30)
            & (assess["assessment_type"] != "Exam")
        ]
        .groupby(["code_module", "code_presentation"])["id_assessment"]
        .count()
        .reset_index()
        .rename(columns={"id_assessment": "num_assessments_due_30d"})
    )

    assess_merged = pd.merge(st_assess, assess, on="id_assessment", how="inner")
    assess_merged["delay"] = assess_merged["date_submitted"] - assess_merged["date"]

    # Full-term aggregates (DESCRIPTIVE ONLY — leakage if used in Day-30 models)
    tma = assess_merged[assess_merged["assessment_type"] == "TMA"]
    cma = assess_merged[assess_merged["assessment_type"] == "CMA"]
    exam = assess_merged[assess_merged["assessment_type"] == "Exam"]

    assess_agg = (
        assess_merged.groupby(group_keys)
        .agg(
            mean_score=("score", "mean"),
            num_assessments_submitted=("id_assessment", "count"),
            avg_submission_delay=("delay", "mean"),
        )
        .reset_index()
    )

    # Credit/weight-weighted full-term assessment score (using positive weights & valid scores)
    weighted_valid = assess_merged[
        assess_merged["score"].notna() & (assess_merged["weight"] > 0)
    ].copy()
    weighted_valid["score_x_weight"] = weighted_valid["score"] * weighted_valid["weight"]
    weighted_agg = (
        weighted_valid.groupby(group_keys)
        .agg(
            _sw=("score_x_weight", "sum"),
            _w=("weight", "sum"),
        )
        .reset_index()
    )
    weighted_agg["weighted_mean_score"] = weighted_agg["_sw"] / weighted_agg["_w"]
    weighted_agg = weighted_agg[group_keys + ["weighted_mean_score"]]

    tma_agg = (
        tma.groupby(group_keys)["score"]
        .mean()
        .reset_index()
        .rename(columns={"score": "mean_tma_score"})
    )
    cma_agg = (
        cma.groupby(group_keys)["score"]
        .mean()
        .reset_index()
        .rename(columns={"score": "mean_cma_score"})
    )
    exam_agg = (
        exam.groupby(group_keys)["score"]
        .mean()
        .reset_index()
        .rename(columns={"score": "exam_score"})
    )

    # Strictly Day-30 assessments: submitted on or before Day 30 AND not banked from prior term
    assess_30d = assess_merged[
        (assess_merged["date_submitted"] <= 30) & (assess_merged["is_banked"] == 0)
    ]
    assess_30d_agg = (
        assess_30d.groupby(group_keys)
        .agg(
            first_30d_avg_score=("score", "mean"),
            first_30d_submission_delay=("delay", "mean"),
            num_submissions_30d=("id_assessment", "count"),
        )
        .reset_index()
    )

    assess_all = assess_agg.merge(weighted_agg, on=group_keys, how="left")
    assess_all = assess_all.merge(tma_agg, on=group_keys, how="left")
    assess_all = assess_all.merge(cma_agg, on=group_keys, how="left")
    assess_all = assess_all.merge(exam_agg, on=group_keys, how="left")
    assess_all = assess_all.merge(assess_30d_agg, on=group_keys, how="left")

    # ------------------------------------------------------------------
    # 4. Merge Student Info, Registration, Courses, VLE & Assessments
    # ------------------------------------------------------------------
    print("4/5 Merging studentInfo, registration, courses, VLE, and assessments...")
    st_info = pd.read_csv(folder / "studentInfo.csv")
    st_reg = pd.read_csv(folder / "studentRegistration.csv")
    courses = pd.read_csv(folder / "courses.csv")

    # Clean imd_band: fix missing '%' in '10-20' and label NaN as 'Unknown'
    st_info["imd_band"] = (
        st_info["imd_band"]
        .replace({"10-20": "10-20%"})
        .fillna("Unknown")
    )

    master = pd.merge(st_info, st_reg, on=group_keys, how="left")
    master = pd.merge(master, courses, on=["code_module", "code_presentation"], how="left")
    master = pd.merge(master, due_30d, on=["code_module", "code_presentation"], how="left")
    master = pd.merge(master, vle_agg, on=group_keys, how="left")
    master = pd.merge(master, assess_all, on=group_keys, how="left")

    # Zero-fill click, active-day, and submission-count columns for students with 0 activity
    zero_fill_cols = [
        "total_clicks",
        "clicks_pre_course",
        "clicks_first_30d",
        "clicks_after_30d",
        "clicks_days_0_14",
        "clicks_days_15_30",
        "clicks_forum",
        "clicks_content",
        "clicks_quiz",
        "clicks_homepage",
        "clicks_url",
        "clicks_forum_30d",
        "clicks_content_30d",
        "clicks_quiz_30d",
        "clicks_homepage_30d",
        "clicks_url_30d",
        "active_days_count",
        "active_days_30d",
        "active_days_pre_course",
        "num_assessments_due_30d",
        "num_submissions_30d",
    ]
    master[zero_fill_cols] = master[zero_fill_cols].fillna(0)

    # Derived zero-leakage Day-30 behavioral features
    master["click_trend_ratio_30d"] = (master["clicks_days_15_30"] + 1.0) / (
        master["clicks_days_0_14"] + 1.0
    )
    master["clicks_per_active_day_30d"] = np.where(
        master["active_days_30d"] > 0,
        master["clicks_first_30d"] / master["active_days_30d"],
        0.0,
    )
    master["has_30d_activity"] = (master["active_days_30d"] > 0).astype(int)
    master["has_30d_submission"] = (master["num_submissions_30d"] > 0).astype(int)
    master["submission_rate_30d"] = np.where(
        master["num_assessments_due_30d"] > 0,
        master["num_submissions_30d"] / master["num_assessments_due_30d"],
        np.nan,
    )
    master["days_before_start_registered"] = -master["date_registration"]

    # Explicit target & cohort flags
    master["is_passed"] = master["final_result"].isin(["Pass", "Distinction"]).astype(int)
    master["is_at_risk"] = master["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    master["is_withdrawn"] = (master["final_result"] == "Withdrawn").astype(int)
    master["has_unregistered"] = master["date_unregistration"].notnull().astype(int)
    master["unregistered_before_start"] = (
        master["date_unregistration"].notna() & (master["date_unregistration"] < 0)
    ).astype(int)
    master["active_at_day_30"] = (
        master["date_unregistration"].isna() | (master["date_unregistration"] > 30)
    ).astype(int)

    # ------------------------------------------------------------------
    # 5. Save to disk & verify integrity
    # ------------------------------------------------------------------
    print(f"5/5 Writing master dataset to: {out_file}...")
    assert len(master) == len(st_info), "Row count mismatch after merge!"
    assert not (master["imd_band"] == "10-20").any(), "Uncleaned imd_band '10-20' remains!"
    assert master["imd_band"].notna().all(), "Unexpected NaN in imd_band!"
    assert (master["is_passed"] + master["is_at_risk"] == 1).all(), "Target parity check failed!"

    master.to_csv(out_file, index=False)

    print("\n" + "=" * 60)
    print("SUCCESS: Zero-leakage Day-30 master pipeline completed!")
    print(f"Total time elapsed : {time.time() - start_time:.2f} seconds")
    print(f"Master shape       : {master.shape[0]:,} rows x {master.shape[1]} columns")
    print(f"Unique students    : {master['id_student'].nunique():,}")
    print(f"Active at Day 30   : {master['active_at_day_30'].sum():,} ({master['active_at_day_30'].mean()*100:.1f}%)")
    print(f"At-risk rate (all) : {master['is_at_risk'].mean()*100:.1f}%")
    print(
        f"At-risk (Day-30 active): "
        f"{master.loc[master['active_at_day_30'] == 1, 'is_at_risk'].mean()*100:.1f}%"
    )
    print("=" * 60)

    print("\nSummary by final_result:")
    summary = master.groupby("final_result").agg(
        student_count=("id_student", "count"),
        mean_total_clicks=("total_clicks", "mean"),
        mean_first_30d_clicks=("clicks_first_30d", "mean"),
        mean_active_days_30d=("active_days_30d", "mean"),
        mean_30d_score=("first_30d_avg_score", "mean"),
        mean_weighted_score=("weighted_mean_score", "mean"),
    )
    print(summary.round(2))
    return master


if __name__ == "__main__":
    run_pipeline()
