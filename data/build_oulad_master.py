"""
OULAD Dataset Aggregator & Feature Engineering Pipeline
DSA 101 Introduction to Data Science · Checkpoint Stage
Merges 7 relational tables (10.6M VLE logs) into a clean, student-course master dataset.
"""

import os
import time
import pandas as pd
import numpy as np

def run_pipeline():
    start_time = time.time()
    folder = os.path.join(os.path.dirname(__file__), 'Open University Learning Analytics Dataset')
    out_file = os.path.join(os.path.dirname(__file__), 'oulad_student_master.csv')

    print(f"Loading data from: {folder}")

    # 1. Load VLE metadata
    print("1/5 Processing VLE metadata...")
    vle = pd.read_csv(os.path.join(folder, 'vle.csv'))
    vle_type_map = dict(zip(vle['id_site'], vle['activity_type']))

    # 2. Process studentVle.csv (10.6M rows)
    print("2/5 Reading and aggregating studentVle.csv (10.6M rows)...")
    t_vle = time.time()
    vle_df = pd.read_csv(
        os.path.join(folder, 'studentVle.csv'),
        dtype={
            'code_module': 'category',
            'code_presentation': 'category',
            'id_student': 'int64',
            'id_site': 'int64',
            'date': 'float32',
            'sum_click': 'int32'
        }
    )
    print(f"Loaded studentVle in {time.time() - t_vle:.2f}s")

    # Map activity types efficiently
    act_series = vle_df['id_site'].map(vle_type_map)

    # Vectorized indicator columns for fast sum
    clicks = vle_df['sum_click'].values
    dates = vle_df['date'].values

    vle_df['clicks_pre_course'] = np.where(dates < 0, clicks, 0)
    vle_df['clicks_first_30d'] = np.where((dates >= 0) & (dates <= 30), clicks, 0)
    vle_df['clicks_after_30d'] = np.where(dates > 30, clicks, 0)

    # Activity categorizations
    vle_df['clicks_forum'] = np.where(act_series == 'forumng', clicks, 0)
    vle_df['clicks_content'] = np.where(act_series.isin(['oucontent', 'resource', 'subpage', 'page']), clicks, 0)
    vle_df['clicks_quiz'] = np.where(act_series.isin(['quiz', 'externalquiz']), clicks, 0)
    vle_df['clicks_homepage'] = np.where(act_series == 'homepage', clicks, 0)
    vle_df['clicks_url'] = np.where(act_series == 'url', clicks, 0)

    # Groupby aggregation
    print("Aggregating VLE features by (code_module, code_presentation, id_student)...")
    vle_agg = vle_df.groupby(
        ['code_module', 'code_presentation', 'id_student'], 
        observed=True
    ).agg({
        'sum_click': 'sum',
        'clicks_pre_course': 'sum',
        'clicks_first_30d': 'sum',
        'clicks_after_30d': 'sum',
        'clicks_forum': 'sum',
        'clicks_content': 'sum',
        'clicks_quiz': 'sum',
        'clicks_homepage': 'sum',
        'clicks_url': 'sum',
        'date': 'nunique'
    }).reset_index()

    vle_agg = vle_agg.rename(columns={
        'sum_click': 'total_clicks',
        'date': 'active_days_count'
    })
    print(f"VLE aggregation finished: {len(vle_agg)} student-module records.")

    # Free memory
    del vle_df
    del act_series

    # 3. Process Assessments & Student Assessments
    print("3/5 Processing assessment submissions and scores...")
    assess = pd.read_csv(os.path.join(folder, 'assessments.csv'))
    st_assess = pd.read_csv(os.path.join(folder, 'studentAssessment.csv'))

    assess_merged = pd.merge(st_assess, assess, on='id_assessment', how='inner')
    assess_merged['delay'] = assess_merged['date_submitted'] - assess_merged['date']

    # Filter by assessment types
    tma = assess_merged[assess_merged['assessment_type'] == 'TMA']
    cma = assess_merged[assess_merged['assessment_type'] == 'CMA']
    exam = assess_merged[assess_merged['assessment_type'] == 'Exam']

    # Aggregate overall assessment metrics
    assess_agg = assess_merged.groupby(
        ['code_module', 'code_presentation', 'id_student']
    ).agg(
        mean_score=('score', 'mean'),
        num_assessments_submitted=('id_assessment', 'count'),
        avg_submission_delay=('delay', 'mean')
    ).reset_index()

    tma_agg = tma.groupby(['code_module', 'code_presentation', 'id_student'])['score'].mean().reset_index().rename(columns={'score': 'mean_tma_score'})
    cma_agg = cma.groupby(['code_module', 'code_presentation', 'id_student'])['score'].mean().reset_index().rename(columns={'score': 'mean_cma_score'})
    exam_agg = exam.groupby(['code_module', 'code_presentation', 'id_student'])['score'].mean().reset_index().rename(columns={'score': 'exam_score'})

    assess_all = assess_agg.merge(tma_agg, on=['code_module', 'code_presentation', 'id_student'], how='left')
    assess_all = assess_all.merge(cma_agg, on=['code_module', 'code_presentation', 'id_student'], how='left')
    assess_all = assess_all.merge(exam_agg, on=['code_module', 'code_presentation', 'id_student'], how='left')

    # 4. Process Student Info, Registration, and Courses
    print("4/5 Merging studentInfo, registration, and course lengths...")
    st_info = pd.read_csv(os.path.join(folder, 'studentInfo.csv'))
    st_reg = pd.read_csv(os.path.join(folder, 'studentRegistration.csv'))
    courses = pd.read_csv(os.path.join(folder, 'courses.csv'))

    master = pd.merge(st_info, st_reg, on=['code_module', 'code_presentation', 'id_student'], how='left')
    master = pd.merge(master, courses, on=['code_module', 'code_presentation'], how='left')
    master = pd.merge(master, vle_agg, on=['code_module', 'code_presentation', 'id_student'], how='left')
    master = pd.merge(master, assess_all, on=['code_module', 'code_presentation', 'id_student'], how='left')

    # Fill NA for click columns (students with 0 activity)
    click_cols = [
        'total_clicks', 'clicks_pre_course', 'clicks_first_30d', 'clicks_after_30d',
        'clicks_forum', 'clicks_content', 'clicks_quiz', 'clicks_homepage', 'clicks_url',
        'active_days_count'
    ]
    master[click_cols] = master[click_cols].fillna(0)

    # Helpful binary flags for ML / analytics
    master['is_passed'] = master['final_result'].isin(['Pass', 'Distinction']).astype(int)
    master['is_withdrawn'] = (master['final_result'] == 'Withdrawn').astype(int)
    master['has_unregistered'] = master['date_unregistration'].notnull().astype(int)

    # 5. Save to disk
    print(f"5/5 Writing master dataset to: {out_file}...")
    master.to_csv(out_file, index=False)

    print("\n" + "="*50)
    print("SUCCESS: Pipeline completed successfully!")
    print(f"Total time elapsed: {time.time() - start_time:.2f} seconds")
    print(f"Master dataset shape: {master.shape[0]} rows x {master.shape[1]} columns")
    print("="*50)

    # Quick inspection printout
    print("\nSummary by final_result:")
    summary = master.groupby('final_result').agg(
        student_count=('id_student', 'count'),
        mean_total_clicks=('total_clicks', 'mean'),
        mean_first_30d_clicks=('clicks_first_30d', 'mean'),
        mean_active_days=('active_days_count', 'mean'),
        mean_assessment_score=('mean_score', 'mean')
    )
    print(summary.round(2))

if __name__ == '__main__':
    run_pipeline()

