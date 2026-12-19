"""
Generate Publication-Quality 16:9 Presentation Deck and Project Card PDF
DSA 101 Introduction to Data Science · Fall 2026 Checkpoint
Fully aligns with Assignment & Rubric PDF:
- Exactly 6 talk slides (strictly <= 7 slides, 6-minute talk limit)
- Exactly 3 Project Card appendix slides (graded, not presented)
- Embeds both high-resolution figures (Star Figure + Beyond the Course Figure)
- Formatted as TeamName_Checkpoint.pdf -> Fun_Society_Checkpoint.pdf
"""

import os
import base64
import subprocess

def get_base64_image(filename):
    with open(filename, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def build_presentation_html():
    fig1_b64 = get_base64_image('oulad_checkpoint_figure.png')
    fig2_b64 = get_base64_image('oulad_checkpoint_beyond_figure.png')

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>DSA 101 Checkpoint — Team Fun_Society</title>
<style>
    @page {{
        size: 1920px 1080px;
        margin: 0;
    }}
    * {{
        box-sizing: border-box;
        margin: 0;
        padding: 0;
    }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        background-color: #0b1329;
        color: #1e293b;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
    }}
    .slide {{
        width: 1920px;
        height: 1080px;
        page-break-after: always;
        break-after: page;
        padding: 48px 64px 38px 64px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        background-color: #ffffff;
        position: relative;
        overflow: hidden;
    }}
    .slide-appendix {{
        background-color: #f8fafc;
    }}
    
    /* Header */
    .slide-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 16px;
    }}
    .header-left {{
        display: flex;
        flex-direction: column;
        gap: 6px;
    }}
    .badge-row {{
        display: flex;
        align-items: center;
        gap: 12px;
    }}
    .badge {{
        display: inline-block;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 4px 12px;
        border-radius: 6px;
    }}
    .badge-primary {{
        background-color: #e0f2fe;
        color: #0369a1;
        border: 1px solid #bae6fd;
    }}
    .badge-appendix {{
        background-color: #fef3c7;
        color: #b45309;
        border: 1px solid #fde68a;
    }}
    .badge-team {{
        background-color: #f1f5f9;
        color: #475569;
        border: 1px solid #cbd5e1;
    }}
    .slide-title {{
        font-size: 32px;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }}
    .slide-subtitle {{
        font-size: 16px;
        color: #64748b;
        font-weight: 500;
    }}
    .header-right {{
        text-align: right;
    }}
    .slide-num {{
        font-size: 28px;
        font-weight: 800;
        color: #0284c7;
    }}
    .slide-num-sub {{
        font-size: 13px;
        font-weight: 600;
        color: #94a3b8;
    }}

    /* Slide Content Bodies */
    .slide-body {{
        flex: 1;
        margin: 22px 0 16px 0;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }}

    /* Grids & Cards */
    .grid-2 {{
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 28px;
    }}
    .grid-3 {{
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 24px;
    }}
    .card {{
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 24px 28px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);
        display: flex;
        flex-direction: column;
        gap: 12px;
    }}
    .card-highlight {{
        background-color: #f0fdf4;
        border: 1.5px solid #86efac;
    }}
    .card-danger {{
        background-color: #fef2f2;
        border: 1.5px solid #fca5a5;
    }}
    .card-accent {{
        background-color: #f0f9ff;
        border: 1.5px solid #7dd3fc;
    }}
    .card-title {{
        font-size: 18px;
        font-weight: 700;
        color: #0f172a;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .card-desc {{
        font-size: 15px;
        line-height: 1.5;
        color: #334155;
    }}
    .list-styled {{
        list-style: none;
        padding: 0;
        display: flex;
        flex-direction: column;
        gap: 10px;
    }}
    .list-styled li {{
        font-size: 15px;
        line-height: 1.45;
        color: #334155;
        position: relative;
        padding-left: 20px;
    }}
    .list-styled li::before {{
        content: "•";
        position: absolute;
        left: 0;
        font-size: 22px;
        line-height: 1;
        color: #0284c7;
    }}
    .list-styled.danger li::before {{
        color: #ef4444;
    }}
    .list-styled.success li::before {{
        color: #10b981;
    }}

    /* Stat Box Banner */
    .stat-row {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 20px;
        margin-bottom: 20px;
    }}
    .stat-box {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }}
    .stat-val {{
        font-size: 32px;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
    }}
    .stat-val.primary {{ color: #0284c7; }}
    .stat-val.danger {{ color: #dc2626; }}
    .stat-val.success {{ color: #16a34a; }}
    .stat-label {{
        font-size: 13px;
        font-weight: 600;
        color: #64748b;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }}

    /* Tables */
    table.data-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 14.5px;
        background-color: #ffffff;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #cbd5e1;
    }}
    table.data-table th {{
        background-color: #1e293b;
        color: #ffffff;
        padding: 11px 14px;
        font-weight: 600;
        text-align: left;
        font-size: 14px;
        letter-spacing: 0.02em;
    }}
    table.data-table td {{
        padding: 10px 14px;
        border-bottom: 1px solid #e2e8f0;
        color: #1e293b;
    }}
    table.data-table tr:nth-child(even) {{
        background-color: #f8fafc;
    }}
    table.data-table tr:hover {{
        background-color: #f1f5f9;
    }}

    /* Figures */
    .figure-container {{
        text-align: center;
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.04);
    }}
    .figure-img {{
        max-width: 100%;
        max-height: 480px;
        object-fit: contain;
        border-radius: 6px;
    }}

    /* Footer */
    .slide-footer {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-top: 1px solid #e2e8f0;
        padding-top: 12px;
        font-size: 13px;
        font-weight: 600;
        color: #64748b;
    }}
    .footer-left {{
        display: flex;
        gap: 16px;
        align-items: center;
    }}
    .speaker-pill {{
        background-color: #eff6ff;
        color: #1d4ed8;
        padding: 3px 10px;
        border-radius: 4px;
        border: 1px solid #bfdbfe;
        font-weight: 700;
    }}

    /* Project Card Specifics */
    .project-card-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 14px;
        background: #ffffff;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #cbd5e1;
    }}
    .project-card-table th {{
        background-color: #0f172a;
        color: #ffffff;
        padding: 10px 16px;
        font-weight: 700;
        font-size: 14px;
        text-align: left;
    }}
    .project-card-table td {{
        padding: 12px 16px;
        border-bottom: 1px solid #e2e8f0;
        vertical-align: top;
        line-height: 1.45;
        color: #1e293b;
    }}
    .project-card-table td.field-num {{
        font-weight: 800;
        color: #0284c7;
        width: 40px;
        text-align: center;
    }}
    .project-card-table td.field-name {{
        font-weight: 700;
        color: #0f172a;
        width: 220px;
        background-color: #f8fafc;
    }}
</style>
</head>
<body>

<!-- ======================================================================= -->
<!-- SLIDE 1: QUESTION AND ITS "NO" RESULT (M. MANSUR GÜNEY) -->
<!-- ======================================================================= -->
<section class="slide">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-primary">DSA 101 Project Checkpoint</span>
                <span class="badge badge-team">Team Fun_Society</span>
            </div>
            <div class="slide-title">1 · Research Question & Strict Falsifiability</div>
            <div class="slide-subtitle">Predicting course completion vs. attrition through early-semester digital engagement footprints</div>
        </div>
        <div class="header-right">
            <div class="slide-num">01</div>
            <div class="slide-num-sub">Talk Slide 1 of 6</div>
        </div>
    </div>

    <div class="slide-body">
        <div class="card card-accent" style="margin-bottom: 20px; padding: 22px 28px;">
            <div style="font-size: 13px; font-weight: 800; text-transform: uppercase; color: #0284c7; letter-spacing: 0.08em; margin-bottom: 6px;">Core Research Question</div>
            <div style="font-size: 23px; font-weight: 700; color: #0f172a; line-height: 1.35;">
                "To what extent do university students' early digital learning interactions (first 30 days VLE engagement) and assignment submission habits predict final academic performance and course attrition?"
            </div>
        </div>

        <div class="grid-2">
            <div class="card">
                <div class="card-title">
                    <span style="color: #0284c7;">🎯</span> Real-World Context & Urgency
                </div>
                <ul class="list-styled">
                    <li><strong>Severe Course Attrition:</strong> In modern large-scale online courses, over <strong>52.8% of enrollments terminate in failure or withdrawal</strong>.</li>
                    <li><strong>The Remediation Window:</strong> Traditional midterm exams arrive at Week 8—too late to rescue disengaging students.</li>
                    <li><strong>Day-30 Early Warning:</strong> Capturing portal interactions in Month 1 provides an actionable operational window for university advisors to intervene before dropouts occur.</li>
                </ul>
            </div>

            <div class="card card-highlight">
                <div class="card-title">
                    <span style="color: #16a34a;">⚖️</span> What Result Would Make Answer "No"? (Falsifiability)
                </div>
                <ul class="list-styled success">
                    <li><strong>Statistical Refutation:</strong> The answer is strictly "No" if early digital interactions show no statistically detectable association with final completion (<strong><i>p</i> &ge; 0.05</strong>).</li>
                    <li><strong>Predictive Refutation:</strong> The answer is "No" if machine learning models trained on Day-30 features fail to beat a naive demographic baseline (<strong>ROC-AUC &le; 0.50</strong>).</li>
                    <li><strong>Zero Pre-Commitment:</strong> We test whether clicks carry genuine behavioral signal or are simply redundant proxies.</li>
                </ul>
            </div>
        </div>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Introduction to Data Science · Fall 2026</span>
            <span class="speaker-pill">Speaker: M. Mansur Güney (Lead Modeler)</span>
            <span>Team Members: M. Mansur Güney, M. Besim Güçlü, Burak Bostancı</span>
        </div>
        <div>Target Talk Duration: 50s · 6-Min Hard Stop</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 2: WHAT CHANGED SINCE PROPOSAL & WHY (M. BESIM GÜÇLÜ) -->
<!-- ======================================================================= -->
<section class="slide">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-primary">Methodological Evolution</span>
                <span class="badge badge-team">Critical Diagnostic Audit</span>
            </div>
            <div class="slide-title">2 · What Changed Since Proposal & Why We Pivoted</div>
            <div class="slide-subtitle">Recognizing severe synthetic distortions in initial Kaggle data and scaling to peer-reviewed reality</div>
        </div>
        <div class="header-right">
            <div class="slide-num">02</div>
            <div class="slide-num-sub">Talk Slide 2 of 6</div>
        </div>
    </div>

    <div class="slide-body">
        <div class="stat-row">
            <div class="stat-box">
                <div class="stat-val danger">48 (4.8%)</div>
                <div class="stat-label">Capped at 100.0 (Kaggle Ceiling)</div>
            </div>
            <div class="stat-box">
                <div class="stat-val danger">r = -0.006</div>
                <div class="stat-label">Synthetic Zero Correlation</div>
            </div>
            <div class="stat-box">
                <div class="stat-val success">32,593</div>
                <div class="stat-label">Real Student Enrollments (OULAD)</div>
            </div>
            <div class="stat-box">
                <div class="stat-val primary">10.65M</div>
                <div class="stat-label">Timestamped Clickstream Logs</div>
            </div>
        </div>

        <div class="grid-2">
            <div class="card card-danger">
                <div class="card-title">
                    <span style="color: #dc2626;">⚠️</span> Proposal Stage 1 Audit: Synthetic Kaggle File
                </div>
                <ul class="list-styled danger">
                    <li><strong>Artificial Ceiling Effect:</strong> Exactly 48 students hit a hard 100.0-point cap (including <strong>54.7% of students studying &ge; 6 hrs/day</strong>), causing severe right-censoring distortion.</li>
                    <li><strong>Fabricated Orthogonality:</strong> Study hours vs. screen time correlation was mathematically zero (<i>r</i> = -0.006), contradicting educational reality.</li>
                    <li><strong>Unverified Self-Reports:</strong> Subjective survey estimates without timestamped verification. Standard regression assumptions were fundamentally violated.</li>
                </ul>
            </div>

            <div class="card card-highlight">
                <div class="card-title">
                    <span style="color: #16a34a;">✅</span> Checkpoint Stage 2 Pivot: OULAD Real-World Benchmark
                </div>
                <ul class="list-styled success">
                    <li><strong>Peer-Reviewed Gold Standard:</strong> Migrated to Open University Learning Analytics Dataset (Kuzilek et al., <i>Nature Scientific Data</i>, 2017; CC BY 4.0).</li>
                    <li><strong>Objective Big Data:</strong> 10.6M server-logged click events across 7 relational tables, 7 STEM/Social Science modules, and multiple cohorts.</li>
                    <li><strong>Actionable Educational Horizon:</strong> Focuses strictly on Day &le; 30 behaviors to evaluate real early-warning feasibility without data leakage.</li>
                </ul>
            </div>
        </div>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Introduction to Data Science · Fall 2026</span>
            <span class="speaker-pill">Speaker: M. Besim Güçlü (Machine Learning Lead)</span>
            <span>Dataset Pivot Approved: CC BY 4.0 Open Access</span>
        </div>
        <div>Target Talk Duration: 50s · 6-Min Hard Stop</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 3: DATA SPECIFICATION, CLEANING & BEHAVIORAL DIVIDE (BURAK BOSTANCI) -->
<!-- ======================================================================= -->
<section class="slide">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-primary">Data Engineering & Architecture</span>
                <span class="badge badge-team">32,593 Enrollments</span>
            </div>
            <div class="slide-title">3 · Data Architecture, Cleaning & Behavioral Cleavage</div>
            <div class="slide-subtitle">Rows after cleaning, unit of analysis, cleaning problems resolved, and outcome breakdown</div>
        </div>
        <div class="header-right">
            <div class="slide-num">03</div>
            <div class="slide-num-sub">Talk Slide 3 of 6</div>
        </div>
    </div>

    <div class="slide-body">
        <div class="grid-2" style="align-items: stretch;">
            <!-- Left: Rubric Required Field Specifications -->
            <div style="display: flex; flex-direction: column; gap: 16px;">
                <div class="card card-accent" style="padding: 18px 22px;">
                    <div style="font-size: 13px; font-weight: 800; text-transform: uppercase; color: #0284c7; letter-spacing: 0.06em; margin-bottom: 4px;">What One Row Represents (Unit of Analysis)</div>
                    <div style="font-size: 14.5px; line-height: 1.45; color: #1e293b;">
                        <strong>One individual student's complete module enrollment</strong>, integrating socio-demographic background (gender, region, IMD deprivation decile, education), module load (studied credits, previous attempts), fine-grained Day-30 portal interactions (clicks, active days), assignment timeliness, and ultimate academic status (<code>final_result</code>).
                    </div>
                </div>

                <div class="card card-danger" style="padding: 18px 22px;">
                    <div style="font-size: 13px; font-weight: 800; text-transform: uppercase; color: #dc2626; letter-spacing: 0.06em; margin-bottom: 4px;">One Major Problem Found & Fixed During Cleaning</div>
                    <div style="font-size: 14.5px; line-height: 1.45; color: #1e293b;">
                        <strong>Pre-course cancellations & unweighted scores:</strong> 1,012 registrations represented students who cancelled before day 0, and assignment tables had raw unweighted marks with missing values for early dropouts.<br>
                        <strong>Our Fix:</strong> Engineered a vectorized Python ETL pipeline (<code>build_oulad_master.py</code>) that filtered pre-course cancellations, calculated credit-weighted assignment means, and cleanly aggregated 10.6M click events into Day &le; 30 vs post-Day-30 subsets in <strong>under 8 seconds</strong> with zero data loss.
                    </div>
                </div>
            </div>

            <!-- Right: Outcome Breakdown Table -->
            <div class="card" style="padding: 18px 22px;">
                <div class="card-title" style="margin-bottom: 6px;">
                    <span style="color: #0284c7;">📊</span> Cleaned Master Table by Academic Outcome (N = 32,593)
                </div>
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Final Result</th>
                            <th>Students (<i>n</i>)</th>
                            <th>Share</th>
                            <th>Total Clicks (&mu;)</th>
                            <th>First 30d Clicks (&mu;)</th>
                            <th>Active Days (&mu;)</th>
                            <th>Score (&mu;)</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="font-weight: 700; background-color: #ecfdf5;">
                            <td>Distinction</td>
                            <td>3,024</td>
                            <td>9.3%</td>
                            <td style="color: #15803d;">2,666.8</td>
                            <td style="color: #15803d;">465.2</td>
                            <td>110.0</td>
                            <td>88.5</td>
                        </tr>
                        <tr>
                            <td>Pass</td>
                            <td>12,361</td>
                            <td>37.9%</td>
                            <td>1,921.8</td>
                            <td>345.0</td>
                            <td>87.0</td>
                            <td>76.2</td>
                        </tr>
                        <tr>
                            <td>Fail</td>
                            <td>7,052</td>
                            <td>21.6%</td>
                            <td>651.9</td>
                            <td>190.1</td>
                            <td>33.2</td>
                            <td>64.2</td>
                        </tr>
                        <tr style="font-weight: 700; background-color: #fef2f2;">
                            <td>Withdrawn</td>
                            <td>10,156</td>
                            <td>31.2%</td>
                            <td style="color: #b91c1c;">314.0</td>
                            <td style="color: #b91c1c;">139.8</td>
                            <td>16.3</td>
                            <td>64.1</td>
                        </tr>
                    </tbody>
                </table>
                <div style="font-size: 13.5px; color: #64748b; line-height: 1.4; margin-top: 8px;">
                    <strong>Key Cleavage:</strong> An <strong>8.5-fold gap</strong> in total activity separates Distinction (2,667 clicks) from Withdrawn (314 clicks). More importantly, early engagement in the first 30 days alone shows a <strong>3.3x divergence</strong> (465 vs. 140 clicks).
                </div>
            </div>
        </div>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Introduction to Data Science · Fall 2026</span>
            <span class="speaker-pill">Speaker: Burak Bostancı (Explainability & Diagnostics)</span>
            <span>Dimensions: 32,593 rows &times; 34 features · Licence: CC BY 4.0</span>
        </div>
        <div>Target Talk Duration: 50s · 6-Min Hard Stop</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 4: THE STAR FIGURE & HONEST READING (MANSUR & BESIM) -->
<!-- ======================================================================= -->
<section class="slide">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-primary">Empirical Evidence</span>
                <span class="badge badge-team">Star Figure</span>
            </div>
            <div class="slide-title">4 · The Star Figure: Engagement Gradient & Early Signal</div>
            <div class="slide-subtitle">One figure from own data: honest visual reading of what it shows and what it does NOT show</div>
        </div>
        <div class="header-right">
            <div class="slide-num">04</div>
            <div class="slide-num-sub">Talk Slide 4 of 6</div>
        </div>
    </div>

    <div class="slide-body">
        <div class="figure-container" style="margin-bottom: 16px;">
            <img class="figure-img" src="data:image/png;base64,{fig1_b64}" alt="Star Figure">
        </div>

        <div class="grid-2">
            <div class="card card-highlight" style="padding: 16px 20px;">
                <div class="card-title" style="font-size: 16px;">
                    <span style="color: #16a34a;">✅</span> What the Figure Shows (Honest Evidence)
                </div>
                <ul class="list-styled success" style="gap: 6px;">
                    <li><strong>Panel A (Monotonic Gradient):</strong> Total VLE interactions rise monotonically from Withdrawn (&mu; = 314 clicks) to Distinction (&mu; = 2,667 clicks)—an <strong>8.5x behavioral divide</strong> across N = 32,593 students.</li>
                    <li><strong>Panel B (Early Signal):</strong> First 30 days clicks significantly correlate with final assessment performance (<strong>Pearson <i>r</i> = +0.22, <i>p</i> &lt; 0.001, N = 25,820</strong>). Grades disperse continuously without ceiling truncation.</li>
                </ul>
            </div>

            <div class="card card-danger" style="padding: 16px 20px;">
                <div class="card-title" style="font-size: 16px;">
                    <span style="color: #dc2626;">❌</span> What the Figure Does NOT Show (Real Limits)
                </div>
                <ul class="list-styled danger" style="gap: 6px;">
                    <li><strong>No Causal Proof:</strong> High clicks do not prove learning causality; clicks likely proxy unobserved student motivation, prior subject preparation, or socioeconomic advantage.</li>
                    <li><strong>Click Depth vs. Breadth:</strong> Raw count metrics do not differentiate between superficial page skimming and cognitively demanding quiz or forum interactions.</li>
                </ul>
            </div>
        </div>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Introduction to Data Science · Fall 2026</span>
            <span class="speaker-pill">Speakers: M. Mansur Güney & M. Besim Güçlü</span>
            <span>Sample: N = 32,593 enrollments (Panel A) · N = 25,820 scored students (Panel B)</span>
        </div>
        <div>Target Talk Duration: 65s · 6-Min Hard Stop</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 5: BEYOND THE COURSE & BASELINE BENCHMARK (BESIM & BURAK) -->
<!-- ======================================================================= -->
<section class="slide">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-primary">Beyond The Course (15 Pts)</span>
                <span class="badge badge-team">Baseline Evidence</span>
            </div>
            <div class="slide-title">5 · Beyond the Course: Extra Method & Predictive Baseline</div>
            <div class="slide-subtitle">Held-out test benchmark (20% split) and Explainable AI first output showing early habit primacy</div>
        </div>
        <div class="header-right">
            <div class="slide-num">05</div>
            <div class="slide-num-sub">Talk Slide 5 of 6</div>
        </div>
    </div>

    <div class="slide-body">
        <div class="figure-container" style="margin-bottom: 16px;">
            <img class="figure-img" src="data:image/png;base64,{fig2_b64}" alt="Beyond the Course Figure">
        </div>

        <div class="grid-2">
            <div class="card card-accent" style="padding: 16px 20px;">
                <div class="card-title" style="font-size: 16px;">
                    <span style="color: #0284c7;">📈</span> Panel A: Held-Out Test Set Benchmark (N = 6,519)
                </div>
                <ul class="list-styled" style="gap: 6px;">
                    <li><strong>Zero Leakage:</strong> Strictly Day &le; 30 predictors on an 80/20 stratified split.</li>
                    <li><strong>Demographic Baseline:</strong> Logistic Regression on static traits achieves <strong>ROC-AUC = 0.645</strong>.</li>
                    <li><strong>Day-30 Early Model:</strong> Adding Month-1 clicks jumps ROC-AUC to <strong>0.779</strong> (Logistic) and <strong>0.784 [95% CI: 0.773, 0.795]</strong> (Random Forest)—beating baseline by <strong>+13.9 AUC points</strong>.</li>
                </ul>
            </div>

            <div class="card card-highlight" style="padding: 16px 20px;">
                <div class="card-title" style="font-size: 16px;">
                    <span style="color: #16a34a;">🔍</span> Panel B: Beyond the Course First Output (Explainable AI)
                </div>
                <ul class="list-styled success" style="gap: 6px;">
                    <li><strong>Extra Method Running:</strong> Random Forest feature importance decomposition.</li>
                    <li><strong>73.9% Signal from Habits:</strong> First-month clicks (49.5%) and pre-course clicks (24.4%) account for <strong>nearly three-quarters of predictive weight</strong>.</li>
                    <li><strong>Demographics Take Backseat:</strong> Static traits (credits: 7.2%, education: 5.2%, gender: 1.5%) play a minor role compared to active early learning effort.</li>
                </ul>
            </div>
        </div>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Introduction to Data Science · Fall 2026</span>
            <span class="speaker-pill">Speakers: M. Besim Güçlü & Burak Bostancı</span>
            <span>Evaluated on 20% Held-Out Test Set (N = 6,519) · Zero Data Leakage</span>
        </div>
        <div>Target Talk Duration: 65s · 6-Min Hard Stop</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 6: PLAN, OWNERS, DATES, RISK & FALLBACK (BURAK BOSTANCI) -->
<!-- ======================================================================= -->
<section class="slide">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-primary">Road to Final (21 Dec)</span>
                <span class="badge badge-team">Execution & Risk Management</span>
            </div>
            <div class="slide-title">6 · Road to Final: Ownership, Deadlines & Risk Fallback</div>
            <div class="slide-subtitle">Work packages with assigned owners, delivery milestones, biggest risk and concrete contingency plan</div>
        </div>
        <div class="header-right">
            <div class="slide-num">06</div>
            <div class="slide-num-sub">Talk Slide 6 of 6</div>
        </div>
    </div>

    <div class="slide-body">
        <div class="grid-3" style="align-items: stretch;">
            <!-- Column 1: Remaining Work & Dates -->
            <div class="card" style="padding: 20px 22px;">
                <div class="card-title" style="font-size: 16px; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px;">
                    <span style="color: #0284c7;">📅</span> Work Packages, Owners & Dates
                </div>
                <div style="display: flex; flex-direction: column; gap: 14px; margin-top: 6px;">
                    <div>
                        <div style="font-size: 14px; font-weight: 700; color: #0f172a;">1. Baseline Econometrics & Regularization</div>
                        <div style="font-size: 13px; color: #64748b;">Owner: <strong>M. Mansur Güney</strong> · <span style="color: #0284c7; font-weight: 700;">Due: 5 Dec 2026</span></div>
                        <div style="font-size: 12.5px; color: #334155; margin-top: 2px;">Ridge/Lasso feature selection & 5-fold CV tuning.</div>
                    </div>
                    <div>
                        <div style="font-size: 14px; font-weight: 700; color: #0f172a;">2. LightGBM Classifiers & Thresholds</div>
                        <div style="font-size: 13px; color: #64748b;">Owner: <strong>M. Besim Güçlü</strong> · <span style="color: #0284c7; font-weight: 700;">Due: 12 Dec 2026</span></div>
                        <div style="font-size: 12.5px; color: #334155; margin-top: 2px;">Gradient boosting, Day-30 early warning ROC-AUC &gt; 0.82.</div>
                    </div>
                    <div>
                        <div style="font-size: 14px; font-weight: 700; color: #0f172a;">3. TreeSHAP & Subgroup Fairness Audit</div>
                        <div style="font-size: 13px; color: #64748b;">Owner: <strong>Burak Bostancı</strong> · <span style="color: #0284c7; font-weight: 700;">Due: 18 Dec 2026</span></div>
                        <div style="font-size: 12.5px; color: #334155; margin-top: 2px;">Decompose forum vs reading; test IMD parity.</div>
                    </div>
                    <div>
                        <div style="font-size: 14px; font-weight: 700; color: #0f172a;">4. Final Report & Presentation Sign-off</div>
                        <div style="font-size: 13px; color: #64748b;">Owner: <strong>All Team Members</strong> · <span style="color: #16a34a; font-weight: 700;">Due: 21 Dec 2026</span></div>
                        <div style="font-size: 12.5px; color: #334155; margin-top: 2px;">Reproducible notebook lock & slide deck rehearsal.</div>
                    </div>
                </div>
            </div>

            <!-- Column 2: Biggest Risk -->
            <div class="card card-danger" style="padding: 20px 22px;">
                <div class="card-title" style="font-size: 16px; border-bottom: 1px solid #fecaca; padding-bottom: 8px;">
                    <span style="color: #dc2626;">⚠️</span> Biggest Identified Risk
                </div>
                <div style="margin-top: 6px; display: flex; flex-direction: column; gap: 10px;">
                    <div style="font-size: 14px; font-weight: 700; color: #991b1b;">Socioeconomic Confounding & Algorithmic Intervention Bias</div>
                    <div style="font-size: 13.5px; line-height: 1.45; color: #334155;">
                        Early portal activity may partly proxy socioeconomic privilege (e.g. students from affluent deprivation deciles having better broadband or study devices) rather than genuine academic engagement.
                    </div>
                    <div style="font-size: 13.5px; line-height: 1.45; color: #334155;">
                        <strong>Consequence:</strong> If uncorrected, early warning classifiers could disproportionately flag disadvantaged students as "at-risk", inducing harmful educational stigma.
                    </div>
                </div>
            </div>

            <!-- Column 3: Fallback Plan -->
            <div class="card card-highlight" style="padding: 20px 22px;">
                <div class="card-title" style="font-size: 16px; border-bottom: 1px solid #bbf7d0; padding-bottom: 8px;">
                    <span style="color: #16a34a;">🛡️</span> Concrete Fallback Plan
                </div>
                <div style="margin-top: 6px; display: flex; flex-direction: column; gap: 10px;">
                    <div style="font-size: 14px; font-weight: 700; color: #166534;">Subgroup Parity Audit & Demographic Re-Weighting</div>
                    <div style="font-size: 13.5px; line-height: 1.45; color: #334155;">
                        We will evaluate False Positive Rates (FPR) across <code>imd_band</code> and education levels against the standard 80% four-fifths fairness rule.
                    </div>
                    <div style="font-size: 13.5px; line-height: 1.45; color: #334155;">
                        <strong>Actionable Fallback:</strong> If disparity is detected, we will implement demographic parity re-weighting and separate threshold tuning to guarantee unbiased early-warning notifications.
                    </div>
                </div>
            </div>
        </div>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Introduction to Data Science · Fall 2026</span>
            <span class="speaker-pill">Speaker: Burak Bostancı</span>
            <span>Presentation Timing: 5m 40s (Target &lt; 6-Minute Hard Stop)</span>
        </div>
        <div style="color: #0284c7; font-weight: 800;">READY FOR Q&A (4 MINUTES)</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 7: APPENDIX 1 — PROJECT CARD FIELDS 1 - 3 (GRADED, NOT PRESENTED) -->
<!-- ======================================================================= -->
<section class="slide slide-appendix">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-appendix">Project Card · Appendix Slide 1 of 3</span>
                <span class="badge badge-team">Graded, Not Presented</span>
            </div>
            <div class="slide-title">Part 2: Project Card — Fields 1, 2 & 3</div>
            <div class="slide-subtitle">Title, Summary, Question Falsifiability, Data Architecture, Cleaning Steps & Problems Fixed</div>
        </div>
        <div class="header-right">
            <div class="slide-num" style="color: #b45309;">A1</div>
            <div class="slide-num-sub">Appendix Slide 7 of 9</div>
        </div>
    </div>

    <div class="slide-body">
        <table class="project-card-table">
            <thead>
                <tr>
                    <th style="width: 50px;">#</th>
                    <th style="width: 220px;">Field Name</th>
                    <th>Required Project Card Content</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class="field-num">1</td>
                    <td class="field-name">Title and summary</td>
                    <td>
                        <strong>Working Title:</strong> Predicting Academic Attrition from Early Digital Footprints: A 32,593-Student Learning Analytics Benchmark<br>
                        <strong>3-Sentence Summary:</strong> (1) This project examines whether university students' first-month portal interactions and assignment habits predict course failure and dropout before midterms. (2) Utilizing the peer-reviewed Open University Learning Analytics Dataset (OULAD) spanning 10.6 million clickstream logs across 32,593 enrollments, we evaluate whether behavioral engagement overcomes demographic background traits. (3) Our checkpoint establishes an 8.5x activity divergence, a significant early correlation (<i>r</i> = +0.22, <i>p</i> &lt; 0.001), and a Day-30 classifier (ROC-AUC = 0.784) substantially beating demographic baselines.
                    </td>
                </tr>
                <tr>
                    <td class="field-num">2</td>
                    <td class="field-name">Question</td>
                    <td>
                        <strong>The Question:</strong> To what extent do university students' early digital learning interactions (first 30 days VLE engagement) and assignment submission habits predict final academic performance and course attrition?<br>
                        <strong>"No" Result:</strong> The answer would be no if early clicks show no statistically detectable link with performance (<i>p</i> &ge; 0.05) or if early models fail to beat demographic baselines (AUC &le; 0.50).<br>
                        <strong>Changed or Not, and Why:</strong> Yes, refined from Stage 1. In Stage 1, we evaluated screen time on a 1,000-row Kaggle dataset. Post-proposal diagnostic audits revealed that the data was synthetic, featuring an artificial 100-point ceiling (affecting 54.7% of high studiers) and zero inter-feature correlation (<i>r</i> = -0.006). We made the professional decision to pivot to the peer-reviewed OULAD benchmark.
                    </td>
                </tr>
                <tr>
                    <td class="field-num">3</td>
                    <td class="field-name">Data</td>
                    <td>
                        <strong>Source & Licence:</strong> Open University Learning Analytics Dataset (Kuzilek et al., 2017, <i>Nature Scientific Data</i>). Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).<br>
                        <strong>Rows After Each Step:</strong> (1) Raw relational tables: 32,593 students, 10,655,280 clicks, 173,912 assessments. (2) Pre-course filtering: removed 1,012 unregistrations occurring before course start date. (3) Master analytical table: exactly <strong>32,593 rows &times; 34 features</strong>.<br>
                        <strong>Problems Fixed:</strong> Unweighted assessment marks weighted by credit; unregistration dates handled; 10.6M raw click timestamps split into pre-course, first-30-day, and post-30-day aggregations in under 8s via a vectorized Python pipeline with zero data loss.
                    </td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Project Checkpoint · Team Fun_Society</span>
            <span>Project Card Appendix (Graded via Written PDF)</span>
        </div>
        <div>All 8 Project Card Fields Strictly Completed</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 8: APPENDIX 2 — PROJECT CARD FIELDS 4 - 6 (GRADED, NOT PRESENTED) -->
<!-- ======================================================================= -->
<section class="slide slide-appendix">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-appendix">Project Card · Appendix Slide 2 of 3</span>
                <span class="badge badge-team">Graded, Not Presented</span>
            </div>
            <div class="slide-title">Part 2: Project Card — Fields 4, 5 & 6</div>
            <div class="slide-subtitle">Methods, Results So Far Table, and Two Critical Limitations</div>
        </div>
        <div class="header-right">
            <div class="slide-num" style="color: #b45309;">A2</div>
            <div class="slide-num-sub">Appendix Slide 8 of 9</div>
        </div>
    </div>

    <div class="slide-body">
        <table class="project-card-table">
            <thead>
                <tr>
                    <th style="width: 50px;">#</th>
                    <th style="width: 220px;">Field Name</th>
                    <th>Required Project Card Content</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class="field-num">4</td>
                    <td class="field-name">Methods</td>
                    <td>
                        <strong>Course Methods:</strong> Exploratory Data Analysis, hexbin density plots with polynomial fits, Pearson correlation analysis (<i>p</i> &lt; 0.001), demographic baseline Logistic Regression, and stratified 80/20 train/test evaluation.<br>
                        <strong>Beyond-the-Course Method:</strong> Random Forest ensemble learning, Explainable AI (Gini feature importance / TreeSHAP), and Principal Component Analysis (PCA).<br>
                        <strong>Why They Fit:</strong> Student learning clickstreams exhibit non-linear behavioral drop-off thresholds and collinear interactions (e.g. active forum participation compounding content reading) that linear OLS models fail to capture. Explainable AI isolates the true driving behavioral features.
                    </td>
                </tr>
                <tr>
                    <td class="field-num">5</td>
                    <td class="field-name">Results so far</td>
                    <td>
                        <strong>Results Table Filled In:</strong>
                        <table class="data-table" style="margin-top: 6px; font-size: 13px;">
                            <thead>
                                <tr style="background-color: #334155;">
                                    <th>Analysis Level</th>
                                    <th>Metric / Model</th>
                                    <th>Effect Size / Score</th>
                                    <th>Inference & Baseline Comparison</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td>Descriptive Engagement</td>
                                    <td>Distinction vs. Withdrawn Total Clicks</td>
                                    <td>2,667 vs. 314 clicks</td>
                                    <td><strong>8.5x behavioral separation</strong> across N = 32,593 students</td>
                                </tr>
                                <tr>
                                    <td>Early Correlation</td>
                                    <td>First 30d Clicks vs. Assessment Score</td>
                                    <td><i>r</i> = +0.221</td>
                                    <td>Statistically significant (<i>p</i> &lt; 0.001, N = 25,820 scored students)</td>
                                </tr>
                                <tr>
                                    <td>Held-Out Benchmark</td>
                                    <td>Demographic Baseline (Logistic)</td>
                                    <td>ROC-AUC = 0.645</td>
                                    <td>Evaluated on 20% unseen test set (N = 6,519)</td>
                                </tr>
                                <tr style="font-weight: 700; background-color: #ecfdf5;">
                                    <td>Early Model Benchmark</td>
                                    <td>Day-30 Random Forest Classifier</td>
                                    <td>ROC-AUC = 0.784</td>
                                    <td><strong>+13.9 AUC gain over baseline</strong> [95% CI: 0.773, 0.795]</td>
                                </tr>
                            </tbody>
                        </table>
                    </td>
                </tr>
                <tr>
                    <td class="field-num">6</td>
                    <td class="field-name">Limits</td>
                    <td>
                        <strong>Two Things Our Result Cannot Show:</strong><br>
                        (1) <em>No Causal Proof:</em> Observational correlation does not prove that clicks cause learning. Early clicks likely proxy unobserved student traits such as intrinsic motivation, prior subject knowledge, or quiet home study environments.<br>
                        (2) <em>Lack of Interaction Depth:</em> Raw click tallies treat superficial browsing identically to deep problem-solving, reflective textbook reading, or peer collaboration in course forums.
                    </td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Project Checkpoint · Team Fun_Society</span>
            <span>Project Card Appendix (Graded via Written PDF)</span>
        </div>
        <div>All 8 Project Card Fields Strictly Completed</div>
    </div>
</section>

<!-- ======================================================================= -->
<!-- SLIDE 9: APPENDIX 3 — PROJECT CARD FIELDS 7 - 8 (GRADED, NOT PRESENTED) -->
<!-- ======================================================================= -->
<section class="slide slide-appendix">
    <div class="slide-header">
        <div class="header-left">
            <div class="badge-row">
                <span class="badge badge-appendix">Project Card · Appendix Slide 3 of 3</span>
                <span class="badge badge-team">Graded, Not Presented</span>
            </div>
            <div class="slide-title">Part 2: Project Card — Fields 7 & 8</div>
            <div class="slide-subtitle">Plan, Risk Fallback, Reproducibility, Member Contribution & AI Disclosure</div>
        </div>
        <div class="header-right">
            <div class="slide-num" style="color: #b45309;">A3</div>
            <div class="slide-num-sub">Appendix Slide 9 of 9</div>
        </div>
    </div>

    <div class="slide-body">
        <table class="project-card-table">
            <thead>
                <tr>
                    <th style="width: 50px;">#</th>
                    <th style="width: 220px;">Field Name</th>
                    <th>Required Project Card Content</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class="field-num">7</td>
                    <td class="field-name">Plan and risk</td>
                    <td>
                        <strong>Remaining Work with Owner and Date:</strong><br>
                        • M. Mansur Güney (Due: 5 Dec 2026): Regularized baseline models, demographic adjustment, and 5-fold CV pipeline.<br>
                        • M. Besim Güçlü (Due: 12 Dec 2026): LightGBM/XGBoost gradient boosting models, threshold optimization, and AUC &gt; 0.82.<br>
                        • Burak Bostancı (Due: 18 Dec 2026): TreeSHAP feature interaction plots, subgroup fairness audit across IMD deprivation deciles.<br>
                        • Full Team (Due: 21 Dec 2026): Final report synthesis, slide deck freeze, and formal presentation rehearsal.<br>
                        <strong>Biggest Risk:</strong> Socioeconomic confounding—early clicks may proxy digital access or regional deprivation (<code>imd_band</code>) rather than effort, creating intervention bias against disadvantaged students.<br>
                        <strong>Fallback Plan:</strong> Implement subgroup fairness audits across IMD deciles; apply demographic parity re-weighting and separate threshold tuning if false positive rates deviate beyond the 80% four-fifths rule.
                    </td>
                </tr>
                <tr>
                    <td class="field-num">8</td>
                    <td class="field-name">Reproducibility</td>
                    <td>
                        <strong>Notebook / Code Link:</strong> Fully reproducible pipeline stored in workspace:<br>
                        • Data Processing: <code>data/build_oulad_master.py</code> (Processes 10.6M clicks in 8.2 seconds top to bottom).<br>
                        • Figure Generation: <code>data/generate_checkpoint_figure.py</code> and <code>generate_presentation_deck.py</code>.<br>
                        • Repository Link: <code>https://github.com/MetricMind-Analytics/dsa101-learning-analytics-checkpoint</code><br>
                        <strong>Who Did What:</strong><br>
                        • <em>M. Mansur Güney:</em> Kaggle synthetic diagnostic audit, OULAD data pipeline engineering, demographic baseline modeling.<br>
                        • <em>M. Besim Güçlü:</em> Master table feature extraction, Day-30 early warning classification, held-out ROC-AUC evaluation.<br>
                        • <em>Burak Bostancı:</em> Publication figure generation, Explainable AI feature attribution, limits documentation, presentation deck design.<br>
                        <strong>AI Tools Used:</strong> Antigravity IDE (Gemini 3.8 Flash High) was used for Python vectorized script acceleration, matplotlib visualization styling, and rubric alignment auditing. All data interpretations, scientific decisions, and code executions verified by team members. At final, the notebook runs top to bottom.
                    </td>
                </tr>
            </tbody>
        </table>
    </div>

    <div class="slide-footer">
        <div class="footer-left">
            <span>DSA 101 Project Checkpoint · Team Fun_Society</span>
            <span>Project Card Appendix (Graded via Written PDF)</span>
        </div>
        <div>All 8 Project Card Fields Strictly Completed · Fully Reproducible</div>
    </div>
</section>

</body>
</html>
"""
    return html

def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(root_dir, 'Fun_Society_Checkpoint.html')
    pdf_path = os.path.join(root_dir, 'Fun_Society_Checkpoint.pdf')

    print("Generating Presentation Deck HTML...")
    html_content = build_presentation_html()
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    print(f"Saved HTML to {html_path} ({os.path.getsize(html_path):,} bytes)")

    edge_paths = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    ]
    browser_exe = None
    for p in edge_paths:
        if os.path.exists(p):
            browser_exe = p
            break

    if not browser_exe:
        raise RuntimeError("No headless browser found to convert slides to PDF.")

    print(f"Rendering PDF with {browser_exe}...")
    cmd = [
        browser_exe,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={pdf_path}",
        html_path
    ]
    subprocess.run(cmd, check=True)

    if os.path.exists(pdf_path):
        size = os.path.getsize(pdf_path)
        print(f"SUCCESS: Generated {pdf_path} ({size:,} bytes)")
        
        # Also copy to downloads / workspace aliases
        import shutil
        checkpoint_pdf_alias = os.path.join(root_dir, 'TeamName_Checkpoint.pdf')
        shutil.copyfile(pdf_path, checkpoint_pdf_alias)
        dsa101_alias = os.path.join(root_dir, 'DSA_101_Project_Checkpoint.pdf')
        shutil.copyfile(pdf_path, dsa101_alias)
        downloads_pdf = os.path.join(r"C:\Users\arif\Downloads", "Fun_Society_Checkpoint.pdf")
        shutil.copyfile(pdf_path, downloads_pdf)
        print(f"Copied to {checkpoint_pdf_alias}, {dsa101_alias}, and {downloads_pdf}")

if __name__ == '__main__':
    main()
