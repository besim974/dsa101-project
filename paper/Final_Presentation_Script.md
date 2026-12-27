# DSA 101 Final Presentation Script — Team Fun_Society

**Title:** Early Warning And Fairness in Online Higher Education  
**Team Members:** M. Mansur Güney · M. Besim Güçlü · Burak Bostancı  
**Target Duration:** ~8–9 minutes (~3 minutes per speaker)

---

## Speaker Division & Timing Overview

| Speaker | Slides | Focus | Est. Time |
| :--- | :--- | :--- | :---: |
| **M. Mansur Güney** | **Slides 1, 2, 3, 4, 5** | Opening, Problem & Context, OULAD Dataset (Zero-Leakage), 3-Step Pipeline, **Step 1: Linear Baselines & Logit Odds Ratios** | **~3:00** |
| **M. Besim Güçlü** | **Slide 6** & **Slide 9** | **Step 2: Tree Ensembles, Calibration & Confusion Matrix** + **Closing: Robustness, Ablation, Limitations & Future Work** | **~3:00** |
| **Burak Bostancı** | **Slides 7 & 8** | **Step 3: Subgroup Fairness Audit & Mitigation** + **Exact TreeSHAP Explainability** | **~3:00** |

### Quick Delivery Tips
- **Slide 5 bridge:** The slide title shows `0.625 → 0.791 AUC` (the overall project gain), while Panel A displays the linear models reaching `0.773`. Mansur's script naturally bridges this to Besim's Slide 6 (`0.791`).
- **Don't read every number:** On data-heavy slides (Slides 5–8), point to the relevant panel, state the headline takeaway, and highlight only the 2–3 key numbers in bold.
- **Smooth handoffs:** End each section by naming the next speaker so transitions feel rehearsed and seamless.

---

## Slide-by-Slide Spoken Script

### Slide 1 — Title Slide *(Mansur · ~15 sec)*
> "Hello everyone. We are Team Fun_Society — Mansur, Besim, and Burak. Today we are presenting our project on **Early Warning and Fairness in Online Higher Education**. Specifically, we show how a student's first-30-day activity on OULAD can predict academic risk early, without unfairly disadvantaging lower-income socioeconomic groups."

---

### Slide 2 — Problem & Context *(Mansur · ~40 sec)*
> "Online higher education faces a major retention problem: in our dataset, **52.8% of course enrollments end in failure or withdrawal**. Traditional early-warning systems wait until midterms, which is simply too late for meaningful intervention.
>
> Prior work — starting with Kužílek, who introduced OULAD, and later Gardner and Kizilcec — showed an equally important issue: **high overall accuracy can hide serious socioeconomic bias**.
>
> So our core research question is: *Can first-month behavioral activity predict failure or dropout fairly across income groups?* To answer this, we built a **zero-leakage Day-30 benchmark**, opened the model with **exact TreeSHAP explanations**, and implemented **fairness mitigation** across socioeconomic deprivation bands."

---

### Slide 3 — Dataset: OULAD & Zero-Leakage Design *(Mansur · ~45 sec)*
> "We use the Open University Learning Analytics Dataset, or OULAD. It contains **32,593 total enrollments**, **10.6 million virtual learning environment click logs**, and over **173,000 assessment records** across 7 relational tables and 7 course modules. After excluding students who already withdrew before Day 30, we work with **27,466 active enrollments**.
>
> Each row represents one student in one module, using demographics plus Days 0-to-30 activity to predict whether they ultimately fail or withdraw.
>
> Crucially, we enforced a strict **zero-leakage design**: all behavioral features are cut off strictly at Day 30, and because the same student can enroll in multiple modules, we used **5-fold cross-validation grouped by student ID**. That guarantees no student ever appears in both training and test sets."

---

### Slide 4 — Our 3-Step Modeling Pipeline *(Mansur · ~25 sec)*
> "We structured our methodology as a three-step pipeline:
> - In **Step 1**, I built interpretable linear baselines — Ridge, Lasso, and Logistic Regression — to quantify exact risk odds ratios.
> - In **Step 2**, Besim moved beyond linear models using Random Forest, LightGBM, and XGBoost to capture non-linear behavioral patterns.
> - And in **Step 3**, Burak audited the best model for socioeconomic bias, applied fairness mitigation, and ran TreeSHAP to explain what actually drives predictions.
>
> Let's start with Step 1."

---

### Slide 5 — Main Result: Linear Baselines & Logit Odds Ratios *(Mansur · ~60 sec)*
> "Here are our Step 1 results on the held-out test set of **5,493 active students**.
>
> On the left, **Panel A** compares ROC curves. A demographics-only baseline achieves an AUC of **0.625**. Once we add first-30-day behavioral features, Ridge, Lasso, and our interaction model all jump to **0.773 AUC** — nearly a **15-point gain** over demographics alone. And as Besim will show next, tree ensembles push this even further to **0.791**.
>
> On the right, **Panel B** shows the Logistic Regression odds ratios, where green is protective and red indicates higher risk:
> - Submitting an assessment by Day 30 is the strongest protective factor, with an **odds ratio of 0.26**. Higher average scores (**0.67**) and more active study days (**0.68**) also strongly reduce risk.
> - On the risk side, **low prior education** nearly doubles the odds of risk (**OR = 1.90**), and **submission delays** increase risk as well (**1.13**).
> - Importantly, look at the interaction terms at the bottom: **IMD × Day-30 clicks** and **Low Education × Day-30 clicks** are not statistically significant. That means early study engagement protects students consistently across socioeconomic backgrounds.
>
> Now I'll hand it over to Besim to walk through our tree-based models and calibration."

---

### Slide 6 — Step 2: Model Benchmark, Calibration & Confusion Matrix *(Besim · ~1 min 45 sec)*
> "Thank you, Mansur. To see whether non-linear interactions improve early risk detection beyond our 0.773 linear baseline, I tuned and benchmarked Random Forest, XGBoost, and LightGBM on the exact same student-grouped splits.
>
> - Starting with **Panel A (ROC curves)** and **Panel B (Precision-Recall curves)**: all three tree ensembles outperform linear models, and **Optuna-tuned LightGBM leads across every metric**, reaching **0.791 ROC-AUC** and **0.769 PR-AUC** against a 0.440 base prevalence. High Precision-Recall performance matters here because it means the students we flag early are genuinely at risk.
> - Next, **Panel C** evaluates **probability calibration**. In an early-warning system, advisors need risk scores they can trust, not just rankings. LightGBM achieves a **Brier score of 0.182** and an **Expected Calibration Error (ECE) of just 0.016**, closely hugging the diagonal — meaning a predicted 70% risk closely matches a 70% observed failure rate.
> - Finally, **Panel D** shows LightGBM's confusion matrix at the F1-optimal threshold of **τ = 0.35**. At this operating point, we correctly catch **78.1% of at-risk students** — 1,886 true positives — while missing only 9.6%.
>
> However, look at the top-right cell: we also generate **1,174 false alarms** (21.4% of the cohort) — passing students wrongly flagged as at risk. This raises a critical fairness question: *Are those false alarms distributed equally across income groups?* To answer that, I'll pass it to Burak."

---

### Slide 7 — Step 3a: Subgroup Fairness Audit & Mitigation *(Burak · ~1 min 30 sec)*
> "Thanks, Besim. When we audit that single global threshold (**τ = 0.35**) across **IMD socioeconomic deprivation deciles** — from the 0–10% most deprived areas on the left to the 90–100% least deprived areas on the right — we uncover a major disparity.
>
> - Look at the red line in **Panel A**, which tracks the **False Positive Rate**. Passing students from the most deprived areas are wrongly flagged as at-risk **60.0% of the time**, compared to just **20.8%** in the wealthiest areas. That is a **39.2 percentage-point false-alarm gap**, resulting in a four-fifths ratio of **0.35** — far below the 0.80 fairness benchmark.
> - In **Panel B**, we test zero-leakage mitigation strategies to close this gap. Applying **Demographic Parity Re-Weighting** flattens the false-alarm curve dramatically across income deciles, cutting the FPR gap from **39.2 percentage points down to 12.3 percentage points**, and raising the four-fifths ratio from **0.35 to 0.73**. Out-of-fold equalized-FPR group thresholds achieve a very similar **12.6 percentage-point** gap.
> - Best of all, this fairness gain comes at almost **zero accuracy cost**: our F1 score stays virtually unchanged, moving from **0.689 to 0.686**, while recall actually edges slightly up to **0.783**."

---

### Slide 8 — Step 3b: Exact TreeSHAP Explainability *(Burak · ~1 min 15 sec)*
> "Next, we opened the LightGBM black box using **Exact TreeSHAP** on the held-out test set to understand *why* the model makes its predictions.
>
> - **Panel B** gives the big picture: **61.0% of the model's total predictive attribution comes from first-30-day behavioral habits**, compared to **23.6% from static demographics** and **15.4% from course context**. In other words, what students do in the first month matters far more than who they are.
> - **Panel A** lists the top 15 individual predictors. **First-30-day average assessment score** is by far the single strongest signal at **16.8%**, followed by highest education level, course module, submission delay, submission rate, and active study days.
> - Finally, **Panel C** breaks down that 61% behavioral signal: it is overwhelmingly driven by **early assignment performance and timeliness (31.9% of total)** and **overall activity and recency (19.4%)**, whereas passive metrics like forum visits, navigation, or content clicks each contribute only 1–2%. This gives advisors clear, actionable signals to focus on.
>
> I'll now hand it back to Besim to wrap up with our robustness checks, limitations, and future work."

---

### Slide 9 — Robustness, Ablation, Limitations & Future Work *(Besim · ~1 min)*
> "To wrap up, we verified that our conclusions hold under rigorous **robustness and ablation checks**:
> - Including students who dropped out before Day 30 keeps our model ranking identical, and results remain consistent across all 5 student-grouped folds.
> - Our ablation confirms each component's value: removing early behavior drops AUC sharply from **0.791 to 0.625**; removing gradient boosting drops it to **0.773**; and adding our fairness fix slashes the false-alarm gap from **39.2 to 12.3 percentage points** while keeping F1 steady.
>
> We also want to be transparent about our **limitations**:
> - First, these findings are **correlational**, not causal.
> - Second, raw click counts cannot distinguish deep studying from casual browsing.
> - Third, OULAD comes from a single university, and a small socioeconomic gap still remains even after mitigation.
>
> For **future work**, we propose running randomized advisor outreach pilots to test causal impact, building weekly dynamic models rather than a single Day-30 snapshot, and validating our pipeline externally at other institutions.
>
> Thank you for listening — we would be happy to take your questions."

---

## Anticipated Q&A Cheat Sheet (Optional Reference)

1. **Q: Why did you choose Day 30 instead of Day 15 or Day 60?** *(Mansur)*  
   > "Day 30 is the sweet spot: by Day 30, most modules have had their first graded assessment — which TreeSHAP confirmed is our #1 signal — while still leaving enough time in the semester for advisors to intervene before midterms."

2. **Q: Why not just drop the IMD (socioeconomic) feature from the model to fix bias?** *(Burak)*  
   > "Simply dropping IMD — known as 'fairness through unawareness' — doesn't work because other features like prior education, region, and early access patterns act as proxies for income. Re-weighting directly addresses the unequal error rates across groups."

3. **Q: Why did you use τ = 0.35 instead of the default 0.50 threshold?** *(Besim)*  
   > "Because missing an at-risk student is costlier than sending a supportive check-in email. At τ = 0.50, recall is only 60.3%; optimizing F1 gives τ = 0.35, which raises recall to 78.1% with a strong F1 of 0.689."

4. **Q: Why is the four-fifths ratio 0.73 after mitigation instead of ≥ 0.80?** *(Burak)*  
   > "Because the underlying base rate of academic risk is genuinely higher in more deprived deciles (55% vs 35%). Pushing the ratio all the way to 0.80 requires stronger trade-offs in recall or calibration, which is why we noted that a small gap remains and recommended weekly dynamic tracking in future work."
