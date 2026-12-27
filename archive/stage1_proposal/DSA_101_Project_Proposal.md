# DSA 101 Introduction to Data Science · Fall 2026
## Stage 1 of 3: Project Proposal (Submission Template & Presentation Deck)

---

### Team Information
* **Team Name:** MetricMind Analytics
* **Members:**
  * Member 1: [Student Name 1] — Student ID: [100XXXXX]
  * Member 2: [Student Name 2] — Student ID: [100XXXXX]
  * Member 3: [Student Name 3] — Student ID: [100XXXXX]

---

## 1 · Question
**One sentence:** Does daily recreational screen time (social media and video streaming) independently reduce university students' final exam scores after accounting for daily study hours and sleep duration?  
**What result would make the answer no?** The answer would be no if the partial regression coefficient for total recreational screen time is statistically indistinguishable from zero ($p \ge 0.05$) or positive once daily study hours and sleep duration are controlled for in the regression model.

---

## 2 · Dataset
* **Name:** Student Habits vs. Academic Performance Dataset
* **Source & Link:** Kaggle by Jayanta Nath ([https://www.kaggle.com/datasets/jayaantanaath/student-habits-vs-academic-performance](https://www.kaggle.com/datasets/jayaantanaath/student-habits-vs-academic-performance))
* **Licence:** Apache License 2.0 (Permissive open-source)
* **Dimensions:** 1,000 rows $\times$ 16 columns (14 behavioral, lifestyle, demographic, and institutional predictors, 1 unique identifier `student_id`, and 1 continuous outcome `exam_score`). Zero missing values across all columns.
* **What one row represents:** One individual undergraduate student, detailing their demographic background (age, gender), daily time allocations (study hours, social media hours, Netflix hours, sleep duration), physical and mental lifestyle factors (diet quality, exercise frequency, mental health rating), employment status (part-time job), institutional involvement (class attendance percentage, extracurricular activities), familial environment (parental education level, internet quality), and final examination score ($0.0 - 100.0$).

---

## 3 · First Look

![First Look: Exam Score vs Study Hours Stratified by Screen Time and Displacement Test](first_look_figure.png)

* **Key Numbers from Data:**
  * Correlation between study hours and recreational screen time: $r = -0.0061$ ($p = 0.847$).
  * Low screen-time tier ($\le 3.6$ h/day, $n = 339$): Mean study hours = **3.57 h/day**, Mean exam score = **74.32 / 100**.
  * High screen-time tier ($\ge 5.0$ h/day, $n = 346$): Mean study hours = **3.53 h/day**, Mean exam score = **65.53 / 100**.
  * Controlled OLS partial slope for screen time: $\beta = -2.48$ points/hour ($t = -15.02$, $p < 0.001$, controlled for study and sleep hours).
  * Score ceiling cap: Exactly **48 students (4.8%)** have scores capped at $100.0$ ($54.7\%$ of students studying $\ge 6$ h/day).
* **Caption:**
  * **What it shows:** Daily recreational screen time does not trade off against study hours in this cohort ($r = -0.0061$, Panel b); students in high and low screen tiers study almost identical hours ($\approx 3.55$ h/day). However, high screen users suffer an average raw penalty of **8.79 exam points** compared to low screen peers, translating to an independent partial reduction of **2.48 points per additional screen hour** ($p < 0.001$, Panel a).
  * **What it does not show:** It does not prove causal direction (e.g., whether screen fatigue directly degrades cognition vs. disengaged/stressed students seeking digital escape), does not control for unobserved confounders (e.g., course difficulty or baseline student ability), and conceals how the hard upper score cap at $100.0$ compresses variance for high-study students ($>6.5$ h/day).

---

## 4 · Beyond the Course (Optional)
**Idea:** **Censored Regression (Tobit Model) & Explainable AI (SHAP / Partial Dependence)**  
**Why it fits:** 
1. Our dataset exhibits severe right-censoring: $4.8\%$ of all students (and $>54\%$ of those studying $\ge 6$ hours/day) hit the maximum score of $100.0$. Standard OLS linear regression assumes unbounded, homoscedastic errors and underestimates negative effects near the ceiling. A **Tobit model (censored regression)** directly handles capped dependent variables to estimate unbiased latent performance coefficients.
2. We will supplement this with **SHAP (SHapley Additive exPlanations) and partial dependence plots** via gradient-boosted trees (LightGBM/XGBoost) to detect non-linear thresholds—such as whether recreational screen time exhibits a safe tolerance zone ($<2$ h/day) before performance deterioration steepens.

---

## 5 · Biggest Risk
* **What could go wrong:** 
  1. **Synthetic data artifacts & ceiling distortion:** The dataset exhibits statistical hallmarks of a synthetic generating process (near-zero inter-feature correlations, perfectly linear underlying components, and an artificial hard cap at $100.0$). Standard models will suffer from truncation bias, and predictions above 100 will be physically invalid.
  2. **False causal attribution:** Treating observational behavioral correlations as direct academic interventions without addressing unmeasured confounders (e.g., innate academic preparation, semester course difficulty).
* **What we will do about it:**
  1. We will use a **Tobit maximum likelihood estimator** and non-parametric bootstrap resampling alongside baseline OLS to diagnose and correct for ceiling-induced parameter shrinkage.
  2. We will benchmark our findings and effect sizes against peer-reviewed empirical higher-education literature (e.g., OECD PISA survey data and NCES studies) to ground synthetic parameters in verified empirical reality.
  3. We will formulate our conclusions rigorously around observational predictive associations rather than naive causal interventions.

---

## 6 · Plan and Roles
**Deliverables for the Checkpoint (23 November):**
1. Fully reproducible EDA pipeline with distribution plots, interaction heatmaps, and formal ceiling-effect diagnostics.
2. Baseline model suite: Honest $5$-fold cross-validated comparison between OLS, Ridge/Lasso regularized regression, and a Tobit censored model.
3. Non-linear model benchmark (Random Forest / Gradient Boosted Trees) with SHAP feature importance and interaction plots for study vs. screen hours.
4. Draft checkpoint report evaluating whether screen time remains detrimental across all study volume tiers.

**Team Ownership & Roles:**
* **Member 1 (Lead Modeler & Econometrics):** Owns baseline OLS regression, mathematical formulation and fitting of the Tobit censored regression model, and handling the score ceiling cap.
* **Member 2 (Machine Learning & Interpretability):** Owns non-linear tree-based models (Random Forest / LightGBM), cross-validation pipeline, SHAP value computation, and partial dependence curves.
* **Member 3 (EDA, Diagnostics & Literature Benchmarking):** Owns exploratory data analysis, residual diagnostics, empirical literature comparison, visual assets, and synthesis of the checkpoint report.

---
---

# Appendix: 5-Minute In-Class Presentation Guide (5 Slides)

> **Format:** 5 minutes of presentation (strictly timed) followed by 5 minutes of Q&A. Maximum 5 slides. Everyone on the team presents a part.

```
Slide 1: Question, and why it is interesting (1.0 min) — Speaker: Member 1
Slide 2: Dataset: source, size, what a row is (1.0 min) — Speaker: Member 2
Slide 3: First look: your figure or number, read honestly (1.0 min) — Speaker: Member 3
Slide 4: Biggest risk, and an idea to go further (1.5 min) — Speakers: Member 1 & 2
Slide 5: Plan and roles (0.5 min) — Speaker: Member 3
```

### Slide 1: Question & Motivation (1 Minute)
* **Slide Title:** Beyond Displacement: Does Screen Time Directly Hurt Grades?
* **Core Question:** *Does daily recreational screen time independently reduce university students' final exam scores after accounting for daily study hours and sleep?*
* **What Makes the Answer "No":** The partial slope for recreational screen time is statistically indistinguishable from zero ($\beta_{\text{screen}} \approx 0$, $p \ge 0.05$) when conditioning on study hours and sleep.
* **Why It Is Interesting:** Conventional wisdom assumes screen time harms academic achievement simply because it "steals" study time (the *time displacement hypothesis*). If true, a student studying 4 hours while watching 2 hours of Netflix should perform identically to a student studying 4 hours with 0 hours of Netflix. Testing whether screen time imposes an independent penalty tests whether digital recreation induces cognitive fatigue, fragmented attention, or sleep disruption beyond raw study duration.
* **Presenter Script (Member 1):**
  > "Hello everyone. Our project tackles a central debate in modern student life: does screen time inherently degrade academic performance, or does it only matter because it takes away from study hours? Our research question is: *Does daily recreational screen time independently reduce exam scores after accounting for study hours and sleep?* This question is falsifiable: if the partial regression coefficient for screen time is zero or positive after conditioning on study hours, the answer is an unambiguous 'no'. This matters because if screen time only displaces study, then time-management advice is sufficient; but if screen time carries a direct cognitive penalty, then digital consumption itself is an independent risk factor for academic achievement."

---

### Slide 2: Dataset Characteristics (1 Minute)
* **Slide Title:** Dataset: Student Habits vs. Academic Performance
* **Key Specs:**
  * **Source:** Kaggle (by Jayanta Nath), distributed under the open Apache 2.0 license.
  * **Size:** 1,000 students $\times$ 16 attributes, loaded cleanly with zero missing values.
  * **Unit of Observation:** One row represents one individual undergraduate student.
  * **Key Predictor Dimensions:** 
    * *Time allocation:* `study_hours_per_day` (mean 3.55 h), `social_media_hours` (mean 2.51 h), `netflix_hours` (mean 1.82 h), `sleep_hours` (mean 6.47 h).
    * *Contextual controls:* `attendance_percentage` (84.1%), `exercise_frequency`, `mental_health_rating`, `part_time_job`, `parental_education_level`, `internet_quality`.
    * *Target variable:* Continuous `exam_score` ($18.4 - 100.0$, mean 69.60, SD 16.89).
* **Presenter Script (Member 2):**
  > "To investigate this, we loaded a dataset of 1,000 university students from Kaggle under an Apache 2.0 license. Each row captures a single student's daily lifestyle, demographics, and ultimate exam score. The data contains detailed daily time budgets—study hours, social media, video streaming, and sleep—alongside institutional factors like attendance and job status. When we loaded the dataset, it had exactly 1,000 rows and 16 columns with no missing records. The target variable is final exam score, which averages 69.6 points with a standard deviation of 16.9 points across the sample."

---

### Slide 3: First Look & Honest Interpretation (1 Minute)
* **Slide Title:** First Look: An Independent Screen-Time Penalty
* **Visual:** Display `first_look_figure.png` (Panel a and Panel b).
* **Key Observations:**
  * **Panel b (Displacement Test):** $r = -0.0061$ ($p = 0.85$). Study hours and recreational screen hours are completely uncorrelated. High-screen students study just as much as low-screen students ($3.53$ vs $3.57$ h/day).
  * **Panel a (Stratified Exam Scores):** At every study duration up to 6 hours, students with high screen time ($\ge 5.0$ h/day) score roughly 10–13 points lower than peers with low screen time ($\le 3.6$ h/day). The controlled partial slope is $\beta = -2.48$ points per screen hour ($p < 0.001$).
* **Honest Reading (What It Does NOT Show):**
  * It does *not* prove causation: stressed or struggling students may seek escapism on social media.
  * It does *not* reflect unmeasured latent factors like course difficulty or baseline intelligence.
  * It conceals a significant ceiling effect: at study hours $>6.5$ h/day, the regression lines collide because scores are hard-capped at 100.0 ($n=48$ students capped).
* **Presenter Script (Member 3):**
  > "Looking at our data, our first test directly refuted the displacement hypothesis. As you can see in Panel B, study hours and recreational screen hours have a correlation of essentially zero—$r = -0.006$. High-screen students study just as much as low-screen students. Yet in Panel A, when we stratify students by screen time, high screen consumers lag behind low screen consumers by an average of 8.8 exam points, with a controlled penalty of 2.48 points per additional hour of screen time. But we must read this honestly: this observational data cannot prove causation, and notice what happens above 6 hours of study—scores hit a hard ceiling at 100 points, which compresses the data and hides the true variance."

---

### Slide 4: Biggest Risk & Beyond the Course (1.5 Minutes)
* **Slide Title:** Biggest Risk: Ceiling Censoring & Synthetic Artifacts
* **The Risk:**
  1. **Score Ceiling (Right-Censoring):** Exactly 48 students (4.8% of the whole sample, and 54.7% of students studying 6+ hours) hit 100.0. Standard OLS linear regression treats this as an ordinary linear relationship, which creates attenuation bias and underestimates negative effects.
  2. **Synthetic Data Artifacts:** The near-zero correlations between predictors suggest synthetic generation.
* **Our Solution & Beyond the Course Method:**
  * **Tobit Censored Regression:** A maximum-likelihood method from econometrics designed specifically for right-censored dependent variables ($Y^* = X\beta + \epsilon, Y = \min(Y^*, 100)$). It estimates the true latent trajectory without boundary bias.
  * **Explainable AI (SHAP & Partial Dependence):** Using TreeSHAP on gradient-boosted trees to test for non-linear thresholds—such as whether recreational screen time only becomes harmful after crossing a daily threshold of 2 or 3 hours.
* **Presenter Script (Member 1 & Member 2):**
  > *(Member 1)* "Our biggest analytical risk is the score ceiling. Forty-eight students scored exactly 100.0, and among students studying 6 or more hours a day, over 54% hit this hard cap. If we fit a standard linear regression, ordinary least squares underestimates the true slopes because the top scores cannot rise above 100. To solve this, we are going beyond the course curriculum by implementing a Tobit Censored Regression model. Tobit uses maximum likelihood estimation to account for right-censoring, allowing us to estimate the true unconstrained parameters."  
  > *(Member 2)* "In addition, to go beyond simple linear assumptions, we will apply TreeSHAP and partial dependence plots using gradient-boosted trees. This will let us test for non-linear tipping points—for example, whether 1 hour of recreation has zero negative impact, but performance drops sharply after 3 hours."

---

### Slide 5: Plan, Deliverables & Roles (0.5 Minute)
* **Slide Title:** Milestones for November 23 & Team Ownership
* **Milestones for Checkpoint (Nov 23):**
  * Clean, reproducible pipeline with ceiling diagnostics and cross-validated baseline OLS vs. Tobit.
  * Non-linear benchmark (Random Forest / LightGBM) with SHAP dependence plots.
  * Empirical sanity check comparing synthetic parameters to published educational studies.
* **Ownership:**
  * **Member 1:** Lead Modeler (OLS, Tobit formulation, ceiling correction).
  * **Member 2:** Machine Learning Specialist (Tree models, cross-validation, SHAP analysis).
  * **Member 3:** Data & Diagnostics Lead (EDA, residual tests, visualization, report synthesis).
* **Presenter Script (Member 3):**
  > "For our checkpoint on November 23, we will deliver an end-to-end reproducible analysis comparing OLS against Tobit and regularized models, accompanied by SHAP non-linear diagnostics. Member 1 owns the statistical modeling and Tobit implementation, Member 2 leads the tree-based machine learning and SHAP interpretability, and I own the exploratory diagnostics, literature benchmarking, and visualization. Thank you, and we welcome your questions."

---

### Anticipated Q&A Defenses (for the 5-Minute Question Slot)
1. **Q: Isn't this Kaggle dataset synthetic? How can you draw real conclusions?**
   * *Answer:* "Yes, we identified clear statistical markers of synthetic generation—notably near-zero feature collinearity and an exact mathematical ceiling at 100.0. Rather than ignoring this, identifying it is a core strength of our proposal. At the checkpoint, we will use this dataset to demonstrate how ceiling effects distort standard OLS models, and we will benchmark the parameter estimates against real-world educational surveys like PISA to evaluate how closely synthetic data reflects real human behavior."
2. **Q: Why combine Netflix and social media into a single screen time metric?**
   * *Answer:* "In our initial OLS fit, the coefficients for social media hours ($\beta = -2.62$) and Netflix hours ($\beta = -2.28$) were remarkably close in magnitude, and both represent non-academic digital leisure. Combining them into total recreational screen time provides a parsimonious single predictor, but we also retain the option to test them independently in our SHAP interaction models."
3. **Q: Why use Tobit regression instead of just removing the students with scores of 100?**
   * *Answer:* "Dropping the 48 students who scored 100 would introduce severe selection bias, because it truncates our highest-performing, hardest-studying students. Tobit regression retains all 1,000 observations while formally modeling the probability that a student's latent score exceeds the test threshold of 100."
