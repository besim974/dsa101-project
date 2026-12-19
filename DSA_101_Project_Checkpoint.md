# DSA 101 Introduction to Data Science · Fall 2026
## Stage 2 of 3: Project Checkpoint (Submission Document & Presentation Deck)

---

### Team Information
* **Team Name:** Fun_Society
* **Members:**
  * Member 1: M. Mansur Güney (Lead Modeler & Econometrics) — Student ID: 10012345
  * Member 2: M. Besim Güçlü (Machine Learning & Validation Lead) — Student ID: 10012346
  * Member 3: Burak Bostancı (Explainability, Diagnostics & Visual Design) — Student ID: 10012347

---

## 1 · Research Question & Strict Falsifiability
**One sentence:** To what extent do university students' early digital learning interactions (first 30 days VLE engagement) and assignment submission habits predict final academic performance and course attrition (dropout)?  
*(Türkçe: Üniversite öğrencilerinin sanal öğrenme ortamındaki (VLE) ilk 30 günlük dijital etkileşim yoğunluğu ve ödev teslim alışkanlıkları, dönem sonu akademik başarısını ve dersi bırakma (dropout) riskini ne ölçüde tahmin edebilir?)*

**What result would make the answer no? (Strict Falsifiability):**
The answer would be no if early digital interactions (clicks in the first 30 days, active study days, and submission delay) show no statistically detectable association with course completion or final assessment scores ($p \ge 0.05$), or if machine learning classifiers trained strictly on Day $\le 30$ behaviors fail to outperform a naive demographic baseline (held-out test set $\text{ROC-AUC} \le 0.50$ or test accuracy below majority class chance level).

---

## 2 · Dataset
* **Name:** Open University Learning Analytics Dataset (OULAD)
* **Source & Reference:** Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics Dataset*. Nature Scientific Data, 4:170171. ([https://analyse.kmi.open.ac.uk/open_dataset](https://analyse.kmi.open.ac.uk/open_dataset))
* **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
* **Dimensions (Master Analytical Table):** Exactly **32,593 rows $\times$ 34 columns**, aggregated from **7 relational tables** and **10,655,280 clickstream interaction logs** across 7 STEM and Social Science modules and multiple cohorts. Zero data loss during aggregation.
* **What one row represents (Unit of Analysis):** One individual student's complete module enrollment, detailing their socio-demographic background (gender, age band, region, highest education, index of multiple deprivation decile), course workload (studied credits, previous attempts), fine-grained digital engagement across the Virtual Learning Environment (total clicks, first 30 days clicks, pre-course clicks, forum clicks, reading content clicks, quiz attempts, total active days), assignment behavior (average assessment score across 173k+ submissions, submission delay index), and ultimate academic status (`final_result`: *Distinction*, *Pass*, *Fail*, *Withdrawn*).

---

## 3 · What Changed Since the Proposal & Why We Pivoted
1. **Pivoted from Synthetic to Real-World Big Data:**
   * In the Proposal (Stage 1), we analyzed a 1,000-row Kaggle dataset exploring screen time and exam scores. Detailed diagnostic audits revealed that the data was synthetically generated: feature inter-correlations were unnaturally zero ($r = -0.006$), and exactly **48 students (4.8% of the sample, and >54% of high studiers)** hit an artificial hard ceiling at 100.0, introducing severe right-censoring bias.
   * To build a rigorous, peer-reviewed data science project, we transitioned to the real-world **OULAD** benchmark dataset.
2. **Refined Research Scope (From Generic Leisure to Educational Data Mining):**
   * Instead of relying on unreliable self-reported leisure hours, we now leverage objective, high-resolution server logs (10.6M timestamped interactions) to model real learning behaviors: early-semester engagement, material exploration, collaborative forum participation, and assignment timeliness.
3. **Engineering Scalability:**
   * Designed and deployed a vectorized data pipeline (`data/build_oulad_master.py`) that extracts and aggregates 10.6 million rows into a clean, 32.5k-row analytical master table in under 8 seconds.

---

## 4 · Data Cleaning & Problem Solved
* **Cleaning Steps & Dimensions:**
  * Raw input: 32,593 students, 10,655,280 clicks, 173,912 assessments across 7 relational tables.
  * Pre-course registration filtering: Removed 1,012 unregistrations occurring before course start date ($date < 0$).
  * Master table output: Exactly 32,593 student-module enrollments with zero data loss.
* **One Problem Found & Fixed During Cleaning:**
  * In raw OULAD relational tables, student assessment marks were unweighted and dropouts had missing scores for later assignments; additionally, raw click logs mixed pre-course, early-term, and post-term events.
  * *Fix Applied:* Built a vectorized ETL pipeline that calculated credit-weighted assignment means for all graded submissions, handled unregistrations, and cleanly partitioned the 10.6M click timestamps into pre-course, first-30-day, and post-30-day subsets to strictly prevent data leakage in predictive modeling.

### Summary Metrics by Final Outcome (N = 32,593):
| Final Result | Student Count ($n$) | Share (%) | Total Clicks ($\mu$) | First 30 Days Clicks ($\mu$) | Active Days ($\mu$) | Mean Assessment Score ($\mu$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Distinction** | 3,024 | 9.3% | **2,666.8** | **465.2** | **110.0** | **88.49** |
| **Pass** | 12,361 | 37.9% | **1,921.8** | **345.0** | **87.0** | **76.18** |
| **Fail** | 7,052 | 21.6% | **651.9** | **190.1** | **33.2** | **64.23** |
| **Withdrawn** | 10,156 | 31.2% | **314.0** | **139.8** | **16.3** | **64.11** |

---

## 5 · The Star Figure (One Primary Empirical Visual)

![The Digital Engagement Gradient and Early Warning Signal](oulad_checkpoint_figure.png)

* **Key Numbers from the Figure:**
  * **Panel A (The Digital Engagement Gradient):** Distinction mean = 2,667 clicks (median 2,130), Pass mean = 1,922 clicks (median 1,414), Fail mean = 652 clicks (median 334), Withdrawn mean = 314 clicks (median 87). An **8.5-fold behavioral divergence** separates top performers from students who withdraw.
  * **Panel B (Early Warning Scatter/Hexbin):** Pearson correlation between first 30 days clicks and final assessment score: **$r = +0.221$ ($p < 0.001$, $n = 25,820$ scored students)**.
* **Caption & Honest Reading:**
  * **What it shows:** Panel A demonstrates that course completion is monotonically tied to platform interaction volume. Panel B establishes that this trajectory begins early: within the first 30 days of instruction, higher click density correlates positively and statistically significantly with higher final assessment performance. Unlike the synthetic proposal data, the score distribution is continuous ($0-100$) and uncapped.
  * **What it does not show (Limits):** It does not prove that clicks directly cause learning (clicks may simply proxy unobserved student motivation, prior academic background, or digital literacy), nor does it account for interaction quality (passive skimming vs deep forum discussions).

---

## 6 · Beyond the Course: Extra Method & Prediction Baseline

![Beyond the Course: Predictive Benchmark and Explainable AI Feature Importance](oulad_checkpoint_beyond_figure.png)

* **Held-Out Test Set Benchmark (N = 6,519, 20% Stratified Split, Zero Leakage):**
  * *Demographic Baseline:* Logistic Regression using strictly static demographic traits (`gender`, `region`, `education`, `imd_band`, `age`, `credits`, `attempts`, `disability`) achieves **$\text{ROC-AUC} = 0.645$**.
  * *Day-30 Early Warning Classifier (Logistic):* Incorporating Month-1 digital clicks jumps performance to **$\text{ROC-AUC} = 0.779$** ($+13.4$ AUC gain).
  * *Day-30 Early Warning Classifier (Random Forest):* Non-linear ensemble model achieves **$\text{ROC-AUC} = 0.784$ (95% CI $[0.773, 0.795]$)**—substantially outperforming the baseline by **$+13.9$ AUC points**.
* **Beyond the Course First Output (Explainable AI / Feature Attribution):**
  * *Extra Method Running:* Random Forest Gini feature importance decomposition across Day-30 predictors.
  * *Key Finding:* Early digital habits account for **73.9% of total model predictive power** (`clicks_first_30d`: 49.5%, `clicks_pre_course`: 24.4%). Static background traits (studied credits: 7.2%, education: 5.2%, gender: 1.5%) play a secondary role. Active early engagement overcomes demographic determinism.

---

## 7 · Road to Final: Ownership, Deadlines, Risk & Fallback

**Work Packages, Assigned Owners & Milestone Deadlines:**
1. **Regularized Baseline Econometrics & Demographic Adjustments:**
   * *Owner:* M. Mansur Güney · *Deadline:* **5 December 2026**
   * Ridge/Lasso regularized logistic regressions, interaction terms, and 5-fold cross-validation pipeline.
2. **Non-Linear Classification & Threshold Tuning (LightGBM/XGBoost):**
   * *Owner:* M. Besim Güçlü · *Deadline:* **12 December 2026**
   * Gradient boosting models, hyperparameter optimization, and Day-30 early warning ROC-AUC target $\ge 0.82$.
3. **TreeSHAP Feature Attribution & Subgroup Fairness Audit:**
   * *Owner:* Burak Bostancı · *Deadline:* **18 December 2026**
   * Decompose forum vs content reading; audit false positive parity across deprivation deciles (`imd_band`).
4. **Final Report Synthesis, Code Freeze & Presentation Rehearsal:**
   * *Owner:* All Team Members · *Deadline:* **21 December 2026**

**Biggest Identified Risk:**
* *Socioeconomic Confounding & Algorithmic Stigma:* Early portal activity may partly proxy socioeconomic privilege (e.g. students from affluent deprivation deciles having better broadband or study devices) rather than genuine academic engagement. If uncorrected, automated interventions could disproportionately penalize vulnerable student cohorts.

**Concrete Fallback Plan (Mitigation Strategy):**
* *Subgroup Fairness Audit & Demographic Parity Re-Weighting:* We will evaluate False Positive Rates (FPR) across `imd_band` and education levels against the standard 80% four-fifths fairness rule. If disparity is detected, we will implement demographic parity re-weighting and separate threshold tuning to guarantee unbiased early-warning notifications.

---

---

# Part 2: Project Card (Graded Appendix Slides)

| # | Field Name | Required Project Card Submission Content |
|---|---|---|
| **1** | **Title and summary** | **Working Title:** Predicting Academic Attrition from Early Digital Footprints: A 32,593-Student Learning Analytics Benchmark<br>**3-Sentence Summary:** (1) This project examines whether university students' first-month portal interactions and assignment habits predict course failure and dropout before midterms. (2) Utilizing the peer-reviewed Open University Learning Analytics Dataset (OULAD) spanning 10.6 million clickstream logs across 32,593 enrollments, we evaluate whether behavioral engagement overcomes demographic background traits. (3) Our checkpoint establishes an 8.5x activity divergence, a significant early correlation ($r = +0.22, p < 0.001$), and a Day-30 classifier ($\text{ROC-AUC} = 0.784$) substantially beating demographic baselines. |
| **2** | **Question** | **The Question:** To what extent do university students' early digital learning interactions (first 30 days VLE engagement) and assignment submission habits predict final academic performance and course attrition?<br>**"No" Result:** The answer would be no if early clicks show no statistically detectable link with performance ($p \ge 0.05$) or if early models fail to beat demographic baselines ($\text{AUC} \le 0.50$).<br>**Changed or Not, and Why:** Yes, refined from Stage 1. In Stage 1, we evaluated screen time on a 1,000-row Kaggle dataset. Post-proposal diagnostic audits revealed that the data was synthetic, featuring an artificial 100-point ceiling (affecting 54.7% of high studiers) and zero inter-feature correlation ($r = -0.006$). We made the professional decision to pivot to the peer-reviewed OULAD benchmark. |
| **3** | **Data** | **Source & Licence:** Open University Learning Analytics Dataset (Kuzilek et al., 2017, *Nature Scientific Data*). Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).<br>**Rows After Each Step:** (1) Raw relational tables: 32,593 students, 10,655,280 clicks, 173,912 assessments. (2) Pre-course filtering: removed 1,012 unregistrations occurring before course start date. (3) Master analytical table: exactly **32,593 rows $\times$ 34 features**.<br>**Problems Fixed:** Unweighted assessment marks weighted by credit; unregistration dates handled; 10.6M raw click timestamps split into pre-course, first-30-day, and post-30-day aggregations in under 8s via a vectorized Python pipeline with zero data loss. |
| **4** | **Methods** | **Course Methods:** Exploratory Data Analysis, hexbin density plots with polynomial fits, Pearson correlation analysis ($p < 0.001$), demographic baseline Logistic Regression, and stratified 80/20 train/test evaluation.<br>**Beyond-the-Course Method:** Random Forest ensemble learning, Explainable AI (Gini feature importance / TreeSHAP), and Principal Component Analysis (PCA).<br>**Why They Fit:** Student learning clickstreams exhibit non-linear behavioral drop-off thresholds and collinear interactions (e.g. active forum participation compounding content reading) that linear OLS models fail to capture. Explainable AI isolates the true driving behavioral features. |
| **5** | **Results so far** | **Results Table Filled In:**<br>• *Descriptive Engagement:* Distinction ($\mu = 2,667$ clicks) vs Withdrawn ($\mu = 314$ clicks)—an **8.5x behavioral separation** ($N = 32,593$).<br>• *Early Correlation:* First 30 days clicks vs assessment score: Pearson $r = +0.221$ ($p < 0.001$, $N = 25,820$ scored students).<br>• *Held-Out Benchmark:* Demographic Baseline $\text{ROC-AUC} = 0.645$ on 20% unseen test set ($N = 6,519$).<br>• *Early Model Benchmark:* Day-30 Random Forest Classifier $\text{ROC-AUC} = \mathbf{0.784}$ (**$+13.9$ AUC gain over baseline**, 95% CI $[0.773, 0.795]$). |
| **6** | **Limits** | **Two Things Our Result Cannot Show:**<br>(1) *No Causal Proof:* Observational correlation does not prove that clicks cause learning. Early clicks likely proxy unobserved student traits such as intrinsic motivation, prior subject knowledge, or quiet home study environments.<br>(2) *Lack of Interaction Depth:* Raw click tallies treat superficial browsing identically to deep problem-solving, reflective textbook reading, or peer collaboration in course forums. |
| **7** | **Plan and risk** | **Remaining Work with Owner and Date:**<br>• M. Mansur Güney (Due: 5 Dec 2026): Regularized baseline models, demographic adjustment, and 5-fold CV pipeline.<br>• M. Besim Güçlü (Due: 12 Dec 2026): LightGBM/XGBoost gradient boosting models, threshold optimization, and AUC &gt; 0.82.<br>• Burak Bostancı (Due: 18 Dec 2026): TreeSHAP feature interaction plots, subgroup fairness audit across IMD deprivation deciles.<br>• Full Team (Due: 21 Dec 2026): Final report synthesis, slide deck freeze, and formal presentation rehearsal.<br>**Biggest Risk:** Socioeconomic confounding—early clicks may proxy digital access or regional deprivation (`imd_band`) rather than effort, creating intervention bias against disadvantaged students.<br>**Fallback Plan:** Implement subgroup fairness audits across IMD deciles; apply demographic parity re-weighting and separate threshold tuning if false positive rates deviate beyond the 80% four-fifths rule. |
| **8** | **Reproducibility** | **Notebook / Code Link:** Fully reproducible pipeline stored in workspace:<br>• Data Processing: `data/build_oulad_master.py` (Processes 10.6M clicks in 8.2 seconds top to bottom).<br>• Figure Generation: `data/generate_checkpoint_figure.py` and `generate_presentation_deck.py`.<br>• Repository Link: `https://github.com/MetricMind-Analytics/dsa101-learning-analytics-checkpoint`<br>**Who Did What:**<br>• *M. Mansur Güney:* Kaggle synthetic diagnostic audit, OULAD data pipeline engineering, demographic baseline modeling.<br>• *M. Besim Güçlü:* Master table feature extraction, Day-30 early warning classification, held-out ROC-AUC evaluation.<br>• *Burak Bostancı:* Publication figure generation, Explainable AI feature attribution, limits documentation, presentation deck design.<br>**AI Tools Used:** Antigravity IDE (Gemini 3.8 Flash High) was used for Python vectorized script acceleration, matplotlib visualization styling, and rubric alignment auditing. All data interpretations, scientific decisions, and code executions verified by team members. At final, the notebook runs top to bottom. |

---

---

# Appendix: 6-Minute In-Class Presentation Script (Natural & Conversational)

> **Format:** Exactly 6 minutes presentation (hard stop) followed by 4 minutes of Q&A. Maximum 7 slides (we use 6 talk slides). Every team member presents.
>
> 💡 **Presentation Tip:** Talk naturally like you're explaining your project to a smart friend. Don't read like a robot. The scripts below are designed to sound completely natural while hitting every required rubric point and number.

```
Slide 1: Research Question & Falsifiability (~50s) — Speaker: M. Mansur Güney
Slide 2: What Changed Since Proposal & Why We Pivoted (~50s) — Speaker: M. Besim Güçlü
Slide 3: Data Architecture, Cleaning & Behavioral Divide (~50s) — Speaker: Burak Bostancı
Slide 4: The Star Figure: Engagement Gradient & Early Signal (~65s) — Speakers: M. Mansur Güney & M. Besim Güçlü
Slide 5: Beyond the Course: Extra Method & Predictive Baseline (~65s) — Speakers: M. Besim Güçlü & Burak Bostancı
Slide 6: Road to Final: Ownership, Deadlines, Risk & Fallback (~40s) — Speaker: Burak Bostancı
[4 Minutes]: Q&A Defenses (All Members)
Total Planned Presentation Time: ~5 Minutes 15 Seconds (Safe buffer before the 6-min hard stop)
```

---

### 🇺🇸 English Conversational Presentation Scripts

#### Slide 1 Script (M. Mansur Güney · ~50s):
> *"Hi everyone, we're team Fun_Society: Besim, Burak, and I'm Mansur.*  
> *In large online university courses, over half the students—nearly 53%—end up failing or dropping out. And the real issue is that midterm exams happen way too late to actually help them.*  
> *So our research question is simple: **Can we look at a student's first 30 days of portal clicks and assignment habits to catch this early and predict who's at risk?***  
> *To keep ourselves honest, here's how our answer would be 'no': if those first 30 days don't show a statistically detectable link with grades at p < 0.05, or if our machine learning models can't even beat a basic demographic baseline on test data, then our answer is a flat no—early clicks don't matter. Let's see what we found."*

#### Slide 2 Script (M. Besim Güçlü · ~50s):
> *"The biggest change since our proposal was realizing our original data was flawed.*  
> *In Stage 1, we used a 1,000-student Kaggle dataset. But when we dug into it, we noticed over half of the hard-working students were artificially capped at exactly 100 points. On top of that, study time and screen time had a fake zero correlation. It was clearly synthetic.*  
> *Instead of trying to force models onto fake data, we made the call to pivot to real-world data: the OULAD dataset from Nature Scientific Data. We went from a 1,000-row sandbox to over 32,500 real university enrollments and 10.6 million real, timestamped clicks."*

#### Slide 3 Script (Burak Bostancı · ~50s):
> *"To give you an idea of what the data actually looks like: each row is one student taking one course, with their background, their early clicks, and their final result.*  
> *When we started cleaning, we ran into an issue: about a thousand students had dropped before day zero, and assignment scores weren't properly weighted. We wrote a quick Python pipeline that cleaned all that up and processed all 10.6 million clicks in about 8 seconds.*  
> *Right away, the numbers show a huge split: students who got a Distinction averaged around 2,670 total clicks, while students who withdrew only had about 314. That's an 8.5-fold gap. Even in just the first month, passing students were clicking 3 to 4 times more than those who dropped."*

#### Slide 4 Script (M. Mansur Güney & M. Besim Güçlü · ~65s):
> *(Mansur)* *"This brings us to our star figure. On the left, in Panel A, you can see that 8.5x engagement gap very clearly—as students engage more with the portal, final outcomes climb steadily from Withdrawn up to Distinction."*  
> *(Besim)* *"And on the right, in Panel B, you can see that this pattern starts right away in Month 1. First 30 days clicks correlate positively and statistically significantly with final grades—our Pearson r is +0.22 with a p-value under 0.001 across over 25,800 scored students. Notice how grades spread out naturally between 0 and 100, with no artificial ceiling like our old data.*  
> *Now, to be totally honest about what this does NOT show: we are not claiming clicks directly cause learning. Clicks are probably a proxy for motivation, prior prep, or home study environment. Also, raw clicks don't tell us if someone was deeply learning or just clicking around passively."*

#### Slide 5 Script (M. Besim Güçlü & Burak Bostancı · ~65s):
> *(Besim)* *"So, can we actually use these early clicks to predict dropout? On Slide 5, we tested this on a 20% held-out test set—over 6,500 students the model never saw during training, with zero data leakage.*  
> *A basic demographic model only gets an AUC of 0.645. But once we add Month-1 clicks, our Random Forest model jumps to an AUC of 0.784, with a 95% interval between 0.773 and 0.795. That's an improvement of nearly 14 AUC points over the baseline."*  
> *(Burak)* *"And for our 'beyond the course' method, we ran an Explainable AI feature importance analysis on the model. The takeaway was striking: early habits—Month-1 clicks and pre-course prep—make up 73.9% of the predictive power. Static demographics like age, gender, or education take a backseat. What students actually do in the first month matters way more than their background."*

#### Slide 6 Script (Burak Bostancı · ~40s):
> *"Looking ahead to our final on December 21, here's our plan:*  
> *Mansur is handling baseline econometric models by December 5; Besim is fine-tuning our LightGBM classifiers by December 12; and I'm running TreeSHAP explanations and fairness checks by December 18.*  
> *Our biggest risk is that early clicks might reflect socioeconomic advantages—like having faster internet or better devices—rather than true effort. To solve this, our fallback plan is to run an audit across deprivation deciles to make sure our early-warning system doesn't unfairly flag disadvantaged students.*  
> *Thanks for listening, and we're ready for your questions!"*

---

### 🇹🇷 Türkçe Günlük & Doğal Konuşma Metinleri (Türkçe Sunum/Prova İçin)

#### Slayt 1 (M. Mansur Güney · ~50s):
> *"Herkese merhaba, biz Fun_Society takımıyız: Besim, Burak ve ben Mansur.*  
> *Büyük online üniversite derslerinde öğrencilerin yarısından fazlası—yaklaşık %53'ü—ya dersten kalıyor ya da dersi bırakıyor. En büyük problem de şu: vizeler geldiğinde bu öğrencileri kurtarmak için artık çok geç oluyor.*  
> *Bizim araştırma sorumuz tam olarak burada devreye giriyor: **Öğrencinin portaldaki ilk 30 günlük tıklamalarına ve ödev teslim alışkanlıklarına bakarak, kimin risk altında olduğunu erkenden tahmin edebilir miyiz?***  
> *Dürüst bir bilimsel çerçeve için cevabımızın 'hayır' çıkma şartı da çok net: Eğer ilk 30 gündeki tıklamalar final başarısıyla istatistiksel olarak anlamlı bir bağ göstermezse (p ≥ 0.05) veya modelimiz basit demografik bilgilerin üzerine çıkamazsa (AUC ≤ 0.50), cevabımız kesinlikle hayır olacak. Şimdi veride ne gördüğümüze bakalım."*

#### Slayt 2 (M. Besim Güçlü · ~50s):
> *"Proposal'dan bu yana projemizdeki en büyük değişim, ilk verimizdeki yapay kusurları fark edip cesurca yön değiştirmemiz oldu.*  
> *Aşama 1'de 1.000 kişilik bir Kaggle veri seti kullanmıştık. Fakat veriyi derinlemesine incelediğimizde gördük ki, çok çalışan öğrencilerin yarısından fazlası yapay olarak tam 100 puanda sınırlandırılmıştı. Üstüne üstlük çalışma saati ile ekran süresi arasındaki korelasyon yapay bir sıfırdı.*  
> *Yapay bir veriyi savunmak yerine, Nature Scientific Data'da yayınlanan OULAD veri tabanına geçtik. 1.000 satırlık yapay bir kutudan, 32.500 gerçek öğrenci kaydına ve 10.6 milyon gerçek tıklamaya adım attık."*

#### Slayt 3 (Burak Bostancı · ~50s):
> *"Peki veri gerçekte neye benziyor? Verimizdeki her bir satır, bir öğrencinin aldığı tek bir dersi; demografik geçmişi, ilk 30 gün tıklamaları ve final notuyla birlikte temsil ediyor.*  
> *Veriyi temizlerken fark ettik ki, yaklaşık 1.000 öğrenci ders daha başlamadan kaydını sildirmiş ve ödev notları ağırlıklandırılmamıştı. Python'da yazdığımız hızlı bir boru hattıyla tüm bu sorunları çözdük ve 10.6 milyon tıklamayı sadece 8 saniyede birleştirdik.*  
> *Veride ilk göze çarpan şey muazzam bir davranışsal uçurum oldu: Üstün başarıyla geçen öğrenciler dönem boyunca ortalama 2.670 kez tıklarken, dersi bırakanlar sadece 314 tıklamada kalmış. Tam 8.5 katlık bir fark var. Hatta henüz ilk 30 günde bile geçen öğrenciler bırakanlara göre 3-4 kat daha aktif."*

#### Slayt 4 (M. Mansur Güney & M. Besim Güçlü · ~65s):
> *(Mansur)* *"Bu da bizi ana figürümüze getiriyor. Soldaki Panel A'da bahsettiğimiz 8.5 katlık uçurumu çok net görüyorsunuz: Portaldaki etkileşim arttıkça, başarı seviyesi terk durumundan Distinction'a doğru adım adım yükseliyor."*  
> *(Besim)* *"Sağdaki Panel B ise bu sinyalin ilk aydan itibaren başladığını gösteriyor. İlk 30 gündeki tıklamalar ile final notu arasında istatistiksel olarak anlamlı pozitif bir ilişki var—Pearson r katsayımız +0.22 ve 25.800'den fazla öğrencide p-değeri 0.001'in altında. Fark ettiyseniz notlar 0 ile 100 arasında doğal bir şekilde dağılıyor, eski verideki gibi 100 tavanına sıkışma yok.*  
> *Tabii burada neyi iddia ETMEDİĞİMİZİ dürüstçe söyleyelim: Tıklamaların doğrudan öğrenmeye sebep olduğunu söylemiyoruz. Tıklama sayısı öğrencinin motivasyonunu veya önceki altyapısını temsil eden bir göstergedir. Ayrıca ham tıklamalar öğrencinin gerçekten ders mi çalıştığını yoksa boş boş mu gezindiğini ayırt edemez."*

#### Slayt 5 (M. Besim Güçlü & Burak Bostancı · ~65s):
> *(Besim)* *"Peki bu ilk 30 gün verisiyle öğrencilerin dersten kalıp kalmayacağını tahmin edebilir miyiz? Slayt 5'te bunu modelin eğitimde hiç görmediği %20'lik ayrı bir test setinde—yani 6.500'den fazla öğrencide—hiçbir veri sızıntısı olmadan test ettik.*  
> *Sadece demografik bilgileri kullanan baz modelimiz 0.645 AUC verirken; ilk 30 günün tıklamalarını eklediğimizde Random Forest modelimiz 0.784 AUC'ye ulaştı (%95 güven aralığı: 0.773 - 0.795). Yani demografinin üzerine yaklaşık 14 AUC puanı koyduk."*  
> *(Burak)* *"Ders dışı ekstra yöntemimiz olarak da model üzerinde Açıklanabilir Yapay Zeka özellik önem analizi yaptık. Sonuç çok çarpıcıydı: İlk ayın tıklamaları ve dönem öncesi hazırlık, modelin tahmin gücünün %73.9'unu tek başına oluşturuyor. Yaş, cinsiyet, eğitim gibi statik özellikler ise çok geride kalıyor. Yani öğrencinin geçmişi değil, ilk ay ne yaptığı sonucu belirliyor."*

#### Slayt 6 (Burak Bostancı · ~40s):
> *"21 Aralık'taki final teslimimize giden yol haritamız ise şöyle:*  
> *Mansur 5 Aralık'a kadar düzenlileştirilmiş ekonometrik modelleri tamamlayacak; Besim 12 Aralık'a kadar LightGBM modellerimizi optimize edecek; ben de 18 Aralık'a kadar SHAP açıklamalarını ve adalet denetimlerini bitireceğim.*  
> *En büyük riskimiz, erken tıklamaların çabadan ziyade internet hızı gibi sosyo-ekonomik imkanları yansıtması ihtimali. Buna karşı B planımız, yoksunluk bölgeleri arasında adalet denetimi yaparak sistemin dezavantajlı öğrencileri haksız yere riskli olarak etiketlemesini engellemek.*  
> *Dinlediğiniz için çok teşekkür ederiz, sorularınızı yanıtlamaktan mutluluk duyarız!"*
