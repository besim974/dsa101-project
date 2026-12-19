"""
Build Complete 9-Slide PowerPoint Presentation
DSA 101 Checkpoint — Team Fun_Society
Includes:
- Slide 1: Question & Context
- Slide 2: What Changed Since Proposal (Pivot)
- Slide 3: Data Architecture, Cleaning & Outcome Divide (Table text fixed!)
- Slide 4: The Star Figure (Engagement Gradient & Early Signal)
- Slide 5: Beyond the Course (Extra Method & Predictive Baseline) -- NEW!
- Slide 6: Road to Final (Owners, Dates, Risk & Fallback) -- UPDATED!
- Slide 7: Project Card Part 1 (Fields 1-3) -- APPENDIX!
- Slide 8: Project Card Part 2 (Fields 4-6) -- APPENDIX!
- Slide 9: Project Card Part 3 (Fields 7-8) -- APPENDIX!
"""

import os
import shutil
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

def hex_to_rgb(hex_str):
    hex_str = hex_str.lstrip('#')
    return RGBColor(*(int(hex_str[i:i+2], 16) for i in (0, 2, 4)))

def create_complete_presentation():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    base_pptx = os.path.join(root_dir, 'Fun_Society_Checkpoint.pptx')
    out_pptx = os.path.join(root_dir, 'Fun_Society_Checkpoint.pptx')
    if not os.path.exists(base_pptx):
        raise FileNotFoundError(f"Base PPTX template not found at: {base_pptx}")

    prs = Presentation(base_pptx)
    blank_layout = prs.slide_layouts[6]

    # -------------------------------------------------------------
    # 1. Fix Slide 3 (Table Text Color & Explanations)
    # -------------------------------------------------------------
    slide3 = prs.slides[2]
    # Update subtitle
    for shape in slide3.shapes:
        if shape.has_text_frame and '3 · What the Data Turned Out to Be' in shape.text:
            shape.text_frame.text = '3 · Data Architecture, Cleaning & Behavioral Cleavage'
            p = shape.text_frame.paragraphs[0]
            p.font.size = Pt(20)
            p.font.bold = True
            p.font.color.rgb = hex_to_rgb('0F172A')

    # Fix table text colors
    for shape in slide3.shapes:
        if shape.has_table:
            table = shape.table
            for row_idx, row in enumerate(table.rows):
                for cell in row.cells:
                    for paragraph in cell.text_frame.paragraphs:
                        for run in paragraph.runs:
                            if row_idx == 0:
                                run.font.color.rgb = hex_to_rgb('FFFFFF')
                                run.font.bold = True
                            else:
                                run.font.color.rgb = hex_to_rgb('1E293B')
                                run.font.bold = (row_idx in [1, 4])

    # Add rubric requirements note at bottom of slide 3
    s3_note = slide3.shapes.add_textbox(Inches(0.67), Inches(6.15), Inches(12.0), Inches(0.55))
    tf3 = s3_note.text_frame
    tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    p3.text = "Unit of Analysis: One complete student enrollment (demographics, Day-30 clicks, delay, final result). Problem Fixed: 1,012 pre-course cancellations filtered; continuous marks weighted by credit; 10.6M clicks aggregated into Day-30 subsets in under 8s with zero data loss. Licence: CC BY 4.0."
    p3.font.size = Pt(9.5)
    p3.font.color.rgb = hex_to_rgb('64748B')

    # -------------------------------------------------------------
    # 2. Update Slide 4 (Star Figure - ensure clean numbers)
    # -------------------------------------------------------------
    slide4 = prs.slides[3]
    for shape in slide4.shapes:
        if shape.has_text_frame and 'Month-1 Signal' in shape.text:
            shape.text_frame.text = "Month-1 Signal: Early clicks correlate with grades (Pearson r = +0.22, p < 0.001, N = 25,820)."
            p = shape.text_frame.paragraphs[0]
            p.font.size = Pt(11)
            p.font.color.rgb = hex_to_rgb('334155')

    # -------------------------------------------------------------
    # 3. Update Slide 5 (Old Slide 5: Road to Final -> Update with dates & risk/fallback)
    # -------------------------------------------------------------
    slide_road = prs.slides[4]
    for shape in slide_road.shapes:
        if shape.has_text_frame:
            if '5 · Road to Final' in shape.text:
                shape.text_frame.text = '6 · Road to Final (21 December): Ownership, Deadlines & Fallback'
                p = shape.text_frame.paragraphs[0]
                p.font.size = Pt(20)
                p.font.bold = True
                p.font.color.rgb = hex_to_rgb('0F172A')
            elif 'DAY-30 EARLY WARNING' in shape.text:
                shape.text_frame.text = 'PLAN, DEADLINES, BIGGEST RISK & FALLBACK'
                p = shape.text_frame.paragraphs[0]
                p.font.size = Pt(11)
                p.font.bold = True
                p.font.color.rgb = hex_to_rgb('0284C7')

    # Update work packages with dates
    for shape in slide_road.shapes:
        if shape.has_text_frame:
            txt = shape.text.strip()
            if 'M. Mansur Güney:' in txt:
                shape.text_frame.text = "M. Mansur Güney (Due: 5 Dec): Regularized baseline models & 5-fold CV."
                shape.text_frame.paragraphs[0].font.size = Pt(11)
            elif 'M. Besim Güçlü:' in txt:
                shape.text_frame.text = "M. Besim Güçlü (Due: 12 Dec): LightGBM classifiers (AUC > 0.82) & tuning."
                shape.text_frame.paragraphs[0].font.size = Pt(11)
            elif 'Burak Bostancı:' in txt:
                shape.text_frame.text = "Burak Bostancı (Due: 18 Dec): TreeSHAP interactions & fairness audit."
                shape.text_frame.paragraphs[0].font.size = Pt(11)
            elif 'Final Deliverables' in txt:
                shape.text_frame.text = "Biggest Risk & Fallback"
                shape.text_frame.paragraphs[0].font.size = Pt(14)
                shape.text_frame.paragraphs[0].font.bold = True
            elif 'Day-30 Models:' in txt:
                shape.text_frame.text = "Biggest Risk: Early clicks may proxy socioeconomic privilege (imd_band) rather than effort, inducing intervention bias."
                shape.text_frame.paragraphs[0].font.size = Pt(10.5)
            elif 'Honest Metrics:' in txt:
                shape.text_frame.text = "Fallback Plan: Subgroup fairness audit across IMD deciles; apply demographic parity re-weighting if false positive disparity occurs."
                shape.text_frame.paragraphs[0].font.size = Pt(10.5)
            elif 'SHAP & Fairness:' in txt:
                shape.text_frame.text = "Final Sign-off (All, 21 Dec): Final report freeze & formal presentation rehearsal."
                shape.text_frame.paragraphs[0].font.size = Pt(10.5)

    # -------------------------------------------------------------
    # 4. Create Slide 5 (NEW: Beyond the Course & Baseline Evidence)
    # -------------------------------------------------------------
    slide_beyond = prs.slides.add_slide(blank_layout)

    # Accent bar
    acc = slide_beyond.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.67), Inches(0.50), Inches(12.0), Inches(0.06))
    acc.fill.solid()
    acc.fill.fore_color.rgb = hex_to_rgb('0284C7')
    acc.line.color.rgb = hex_to_rgb('0284C7')

    # Category badge
    cat_box = slide_beyond.shapes.add_textbox(Inches(0.67), Inches(0.75), Inches(11.5), Inches(0.25))
    p_cat = cat_box.text_frame.paragraphs[0]
    p_cat.text = "BEYOND THE COURSE (15 PTS) · HELD-OUT TEST BENCHMARK"
    p_cat.font.size = Pt(11)
    p_cat.font.bold = True
    p_cat.font.color.rgb = hex_to_rgb('0284C7')

    # Title
    t_box = slide_beyond.shapes.add_textbox(Inches(0.67), Inches(1.02), Inches(11.5), Inches(0.5))
    p_t = t_box.text_frame.paragraphs[0]
    p_t.text = "5 · Beyond the Course: Extra Method & Predictive Baseline"
    p_t.font.size = Pt(21)
    p_t.font.bold = True
    p_t.font.color.rgb = hex_to_rgb('0F172A')

    # Figure Image (Left side)
    fig_path = 'oulad_checkpoint_beyond_figure.png'
    if os.path.exists(fig_path):
        slide_beyond.shapes.add_picture(fig_path, Inches(0.67), Inches(1.75), Inches(7.5), Inches(4.35))

    # Right Card 1: Benchmark
    c1 = slide_beyond.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.35), Inches(1.75), Inches(4.3), Inches(2.1))
    c1.fill.solid()
    c1.fill.fore_color.rgb = hex_to_rgb('F0F9FF')
    c1.line.color.rgb = hex_to_rgb('7DD3FC')
    
    tb_c1 = slide_beyond.shapes.add_textbox(Inches(8.5), Inches(1.85), Inches(4.0), Inches(1.9))
    tf_c1 = tb_c1.text_frame
    tf_c1.word_wrap = True
    p = tf_c1.paragraphs[0]
    p.text = "Held-Out Test Set Benchmark (N = 6,519)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = hex_to_rgb('0369A1')

    bullets_c1 = [
        "Zero Leakage: Strictly Day <= 30 features on 20% test split.",
        "Demographic Baseline: Logistic Regression AUC = 0.645.",
        "Day-30 Early Model: Random Forest AUC = 0.784 [95% CI: 0.773, 0.795] (+13.9 AUC gain over baseline)."
    ]
    for b in bullets_c1:
        p = tf_c1.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(10.5)
        p.font.color.rgb = hex_to_rgb('1E293B')

    # Right Card 2: Explainable AI First Output
    c2 = slide_beyond.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.35), Inches(4.0), Inches(4.3), Inches(2.1))
    c2.fill.solid()
    c2.fill.fore_color.rgb = hex_to_rgb('F0FDF4')
    c2.line.color.rgb = hex_to_rgb('86EFAC')

    tb_c2 = slide_beyond.shapes.add_textbox(Inches(8.5), Inches(4.1), Inches(4.0), Inches(1.9))
    tf_c2 = tb_c2.text_frame
    tf_c2.word_wrap = True
    p = tf_c2.paragraphs[0]
    p.text = "Beyond the Course First Output (Explainable AI)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = hex_to_rgb('15803D')

    bullets_c2 = [
        "Extra Method Running: Gini feature importance decomposition.",
        "73.9% Signal from Habits: Month-1 clicks (49.5%) and pre-course prep (24.4%) dominate predictive weight.",
        "Demographics Secondary: Credits (7.2%), education (5.2%), and gender (1.5%) play a minor role."
    ]
    for b in bullets_c2:
        p = tf_c2.add_paragraph()
        p.text = "• " + b
        p.font.size = Pt(10.5)
        p.font.color.rgb = hex_to_rgb('1E293B')

    # Footer
    foot = slide_beyond.shapes.add_textbox(Inches(0.67), Inches(6.25), Inches(12.0), Inches(0.4))
    p_foot = foot.text_frame.paragraphs[0]
    p_foot.text = "DSA 101 Introduction to Data Science · Speakers: M. Besim Güçlü & Burak Bostancı · Evaluated on 20% Held-Out Test Set"
    p_foot.font.size = Pt(10)
    p_foot.font.color.rgb = hex_to_rgb('64748B')

    # -------------------------------------------------------------
    # 5. Add Project Card Appendix Slides (Slides 7, 8, 9)
    # -------------------------------------------------------------
    def add_appendix_header(slide, title, subtitle, app_num):
        acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.67), Inches(0.50), Inches(12.0), Inches(0.06))
        acc.fill.solid()
        acc.fill.fore_color.rgb = hex_to_rgb('B45309')
        acc.line.color.rgb = hex_to_rgb('B45309')

        cat = slide.shapes.add_textbox(Inches(0.67), Inches(0.72), Inches(11.5), Inches(0.25))
        p = cat.text_frame.paragraphs[0]
        p.text = f"PROJECT CARD (APPENDIX · GRADED, NOT PRESENTED) · SLIDE {app_num} OF 3"
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = hex_to_rgb('B45309')

        t = slide.shapes.add_textbox(Inches(0.67), Inches(0.98), Inches(11.5), Inches(0.45))
        p = t.text_frame.paragraphs[0]
        p.text = title
        p.font.size = Pt(20)
        p.font.bold = True
        p.font.color.rgb = hex_to_rgb('0F172A')

    # --- Appendix Slide 1: Fields 1 - 3 ---
    s7 = prs.slides.add_slide(blank_layout)
    add_appendix_header(s7, "Part 2: Project Card — Fields 1, 2 & 3", "Title, Summary, Question Falsifiability & Data Architecture", 1)

    t7_shape = s7.shapes.add_table(4, 3, Inches(0.67), Inches(1.65), Inches(12.0), Inches(4.6))
    t7 = t7_shape.table
    t7.columns[0].width = Inches(0.6)
    t7.columns[1].width = Inches(2.2)
    t7.columns[2].width = Inches(9.2)

    headers = ["#", "Field Name", "Required Project Card Content"]
    for i, h in enumerate(headers):
        cell = t7.cell(0, i)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = hex_to_rgb('0F172A')
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = hex_to_rgb('FFFFFF')

    f1_3 = [
        ("1", "Title and summary", "Working Title: Predicting Academic Attrition from Early Digital Footprints: A 32,593-Student Learning Analytics Benchmark.\n3-Sentence Summary: (1) This project examines whether university students' first-month portal interactions and assignment habits predict course failure and dropout before midterms. (2) Utilizing the peer-reviewed OULAD dataset across 10.6M clickstream logs, we evaluate whether behavioral engagement overcomes demographic background. (3) Our checkpoint establishes an 8.5x activity divergence, a significant early correlation (r = +0.22, p < 0.001), and a Day-30 classifier (ROC-AUC = 0.784) substantially beating demographic baselines."),
        ("2", "Question", "The Question: To what extent do university students' early digital learning interactions (first 30 days VLE engagement) and assignment submission habits predict final academic performance and course attrition?\n'No' Result: Answer is no if early clicks show no statistically detectable link with performance (p >= 0.05) or if early models fail to beat demographic baselines (AUC <= 0.50).\nChanged or Not, and Why: Yes, refined from Stage 1. Proposal Kaggle data had an artificial 100-point ceiling (affecting 54.7% of high studiers) and zero correlation (r = -0.006). Pivoted to peer-reviewed OULAD benchmark."),
        ("3", "Data", "Source & Licence: Open University Learning Analytics Dataset (Kuzilek et al., 2017, Nature Scientific Data). Licence: CC BY 4.0.\nRows After Cleaning: Exactly 32,593 rows x 34 features, aggregated from 7 relational tables with zero data loss.\nProblems Fixed: Unregistered students before course start filtered; assignment marks weighted by credit; 10.6M clicks split into pre-course, first-30-day, and post-30-day subsets in under 8s via a vectorized Python pipeline.")
    ]
    for row_idx, (num, name, content) in enumerate(f1_3, start=1):
        c0 = t7.cell(row_idx, 0)
        c0.text = num
        c0.text_frame.paragraphs[0].font.size = Pt(11)
        c0.text_frame.paragraphs[0].font.bold = True
        c0.text_frame.paragraphs[0].font.color.rgb = hex_to_rgb('0284C7')

        c1 = t7.cell(row_idx, 1)
        c1.text = name
        c1.text_frame.paragraphs[0].font.size = Pt(11)
        c1.text_frame.paragraphs[0].font.bold = True

        c2 = t7.cell(row_idx, 2)
        c2.text = content
        for p in c2.text_frame.paragraphs:
            p.font.size = Pt(9.5)
            p.font.color.rgb = hex_to_rgb('1E293B')

    # --- Appendix Slide 2: Fields 4 - 6 ---
    s8 = prs.slides.add_slide(blank_layout)
    add_appendix_header(s8, "Part 2: Project Card — Fields 4, 5 & 6", "Methods, Results So Far Table, and Critical Limitations", 2)

    t8_shape = s8.shapes.add_table(4, 3, Inches(0.67), Inches(1.65), Inches(12.0), Inches(4.6))
    t8 = t8_shape.table
    t8.columns[0].width = Inches(0.6)
    t8.columns[1].width = Inches(2.2)
    t8.columns[2].width = Inches(9.2)

    for i, h in enumerate(headers):
        cell = t8.cell(0, i)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = hex_to_rgb('0F172A')
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = hex_to_rgb('FFFFFF')

    f4_6 = [
        ("4", "Methods", "Course Methods: Exploratory Data Analysis, hexbin density plots with polynomial fits, Pearson correlation analysis (p < 0.001), demographic baseline Logistic Regression, and stratified 80/20 train/test evaluation.\nBeyond-the-Course Method: Random Forest ensemble learning, Explainable AI (Gini feature importance / TreeSHAP), and Principal Component Analysis (PCA).\nWhy They Fit: Clickstream interactions exhibit non-linear drop-off thresholds and collinearity that linear models obscure. Explainable AI isolates true behavioral drivers."),
        ("5", "Results so far", "Results Table:\n• Distinction vs. Withdrawn Total Clicks: 2,667 vs. 314 clicks (8.5x behavioral separation across N = 32,593 students).\n• First 30 Days Clicks vs. Assessment Score: Pearson r = +0.221 (p < 0.001, N = 25,820 scored students).\n• Demographic Baseline (Held-out test set, N = 6,519): ROC-AUC = 0.645.\n• Day-30 Random Forest Classifier (Held-out test set): ROC-AUC = 0.784 [95% CI: 0.773, 0.795] (+13.9 AUC gain over baseline).\n• Feature Importance: First-month clicks (49.5%) + pre-course clicks (24.4%) account for 73.9% of total model predictive power."),
        ("6", "Limits", "Two Things Our Result Cannot Show:\n(1) No Causal Proof: Observational correlation does not prove that clicks directly cause learning. Early clicks likely proxy unobserved motivation, prior subject background, or home study environment.\n(2) Lack of Interaction Depth: Raw click tallies treat superficial browsing identically to deep problem-solving, reflective textbook reading, or peer collaboration in course forums.")
    ]
    for row_idx, (num, name, content) in enumerate(f4_6, start=1):
        c0 = t8.cell(row_idx, 0)
        c0.text = num
        c0.text_frame.paragraphs[0].font.size = Pt(11)
        c0.text_frame.paragraphs[0].font.bold = True
        c0.text_frame.paragraphs[0].font.color.rgb = hex_to_rgb('0284C7')

        c1 = t8.cell(row_idx, 1)
        c1.text = name
        c1.text_frame.paragraphs[0].font.size = Pt(11)
        c1.text_frame.paragraphs[0].font.bold = True

        c2 = t8.cell(row_idx, 2)
        c2.text = content
        for p in c2.text_frame.paragraphs:
            p.font.size = Pt(9.5)
            p.font.color.rgb = hex_to_rgb('1E293B')

    # --- Appendix Slide 3: Fields 7 - 8 ---
    s9 = prs.slides.add_slide(blank_layout)
    add_appendix_header(s9, "Part 2: Project Card — Fields 7 & 8", "Remaining Work with Dates, Risk & Fallback, Reproducibility & AI Disclosure", 3)

    t9_shape = s9.shapes.add_table(3, 3, Inches(0.67), Inches(1.65), Inches(12.0), Inches(4.6))
    t9 = t9_shape.table
    t9.columns[0].width = Inches(0.6)
    t9.columns[1].width = Inches(2.2)
    t9.columns[2].width = Inches(9.2)

    for i, h in enumerate(headers):
        cell = t9.cell(0, i)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = hex_to_rgb('0F172A')
        p = cell.text_frame.paragraphs[0]
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = hex_to_rgb('FFFFFF')

    f7_8 = [
        ("7", "Plan and risk", "Remaining Work with Owner and Date:\n• M. Mansur Güney (Due: 5 Dec 2026): Regularized baseline models, demographic adjustments, and 5-fold CV pipeline.\n• M. Besim Güçlü (Due: 12 Dec 2026): LightGBM/XGBoost gradient boosting models, threshold optimization, and AUC > 0.82.\n• Burak Bostancı (Due: 18 Dec 2026): TreeSHAP feature interaction plots, subgroup fairness audit across IMD deprivation deciles.\n• Full Team (Due: 21 Dec 2026): Final report synthesis, slide deck freeze, and formal presentation rehearsal.\nBiggest Risk: Socioeconomic confounding—early clicks may proxy digital access or regional deprivation (imd_band) rather than effort, creating intervention bias against disadvantaged students.\nFallback Plan: Implement subgroup fairness audits across IMD deciles; apply demographic parity re-weighting and separate threshold tuning if false positive rates deviate beyond the 80% four-fifths rule."),
        ("8", "Reproducibility", "Notebook / Code Link: Fully reproducible pipeline stored in workspace:\n• Data Processing: data/build_oulad_master.py (Processes 10.6M clicks in 8.2 seconds top to bottom).\n• Figure Generation: data/generate_checkpoint_figure.py and generate_presentation_deck.py.\n• Repository Link: https://github.com/besim974/dsa101-project\nWho Did What:\n• M. Mansur Güney: Kaggle synthetic diagnostic audit, OULAD data pipeline engineering, demographic baseline modeling.\n• M. Besim Güçlü: Master table feature extraction, Day-30 early warning classification, held-out ROC-AUC evaluation.\n• Burak Bostancı: Publication figure generation, Explainable AI feature attribution, limits documentation, presentation deck design.\nAI Tools Used: Antigravity IDE (Gemini 3.8 Flash High) was used for Python vectorized script acceleration, matplotlib visualization styling, and rubric alignment auditing. All data interpretations, scientific decisions, and code executions verified by team members. At final, the notebook runs top to bottom.")
    ]
    for row_idx, (num, name, content) in enumerate(f7_8, start=1):
        c0 = t9.cell(row_idx, 0)
        c0.text = num
        c0.text_frame.paragraphs[0].font.size = Pt(11)
        c0.text_frame.paragraphs[0].font.bold = True
        c0.text_frame.paragraphs[0].font.color.rgb = hex_to_rgb('0284C7')

        c1 = t9.cell(row_idx, 1)
        c1.text = name
        c1.text_frame.paragraphs[0].font.size = Pt(11)
        c1.text_frame.paragraphs[0].font.bold = True

        c2 = t9.cell(row_idx, 2)
        c2.text = content
        for p in c2.text_frame.paragraphs:
            p.font.size = Pt(9.5)
            p.font.color.rgb = hex_to_rgb('1E293B')

    # -------------------------------------------------------------
    # 6. Reorder slides so Slide 5 (Beyond) is between Slide 4 and Slide 6
    # -------------------------------------------------------------
    # Current slide order in sldIdLst:
    # 0: S1, 1: S2, 2: S3, 3: S4, 4: S6 (Road), 5: S5 (Beyond), 6: A1, 7: A2, 8: A3
    # We want order:
    # 0: S1, 1: S2, 2: S3, 3: S4, 4: S5 (Beyond), 5: S6 (Road), 6: A1, 7: A2, 8: A3
    sldIdLst = prs._element.sldIdLst
    sldId_beyond = sldIdLst[5] # S5 was added first
    sldIdLst.remove(sldId_beyond)
    sldIdLst.insert(4, sldId_beyond)

    prs.save(out_pptx)
    print(f"SUCCESS: Created {out_pptx} with {len(prs.slides)} slides!")

if __name__ == '__main__':
    create_complete_presentation()
