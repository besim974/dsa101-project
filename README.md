# Early Warning and Fairness in Online Higher Education

**DSA 101 Introduction to Data Science · Fall 2026 · Final Project Repository**  
**Team Fun_Society:**
- **Muhammed Mansur Güney** (`250221021103`) — Zero-Leakage ETL, Student-Grouped Splits, Econometric & Linear Baselines (Part 1)
- **Mustafa Besim Güçlü** (`250221021007`) — Optuna-Tuned Tree Ensembles, Calibration, Threshold Diagnostics, Robustness & Ablation (Parts 2 & 4)
- **Burak Bostancı** (`250221021011`) — Exact TreeSHAP Explainability, Subgroup Fairness Audit & Zero-Leakage Bias Mitigation (Part 3)

**Final Paper (IEEE Two-Column Format):** [`Fun_Society_Final_Paper.pdf`](Fun_Society_Final_Paper.pdf)  
**Final Presentation Slides:** [`Fun_Society_Final_Slides.pptx`](Fun_Society_Final_Slides.pptx)  
**Target Venue:** *IEEE Transactions on Learning Technologies (TLT)*

---

## Executive Summary & Headline Results

Using the peer-reviewed **Open University Learning Analytics Dataset (OULAD)** (32,593 enrollments, 10.65M VLE click logs, 173,912 assessments; CC BY 4.0), we evaluate whether **first-30-day behavioral activity** predicts academic failure or withdrawal accurately *and fairly across socioeconomic deprivation tiers*.

On the operational Day-30 active cohort ($N = 27{,}466$ enrollments; $24{,}787$ unique students; 80/20 student-grouped split with **zero student overlap**; held-out $N_{\text{test}} = 5{,}493$):

| Model / Analysis | Scope | 5-Fold CV ROC-AUC | Held-Out Test ROC-AUC [95% CI] | PR-AUC | Brier | ECE | Test F1 ($\tau_{\text{opt}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1: Demographic Baseline** | Course | $0.6419 \pm 0.0070$ | $0.6246\ [0.609, 0.639]$ | $0.5631$ | $0.2347$ | $0.017$ | $0.613\ (0.31)$ |
| **M2: Day-30 Ridge L2** | Course | $0.7785 \pm 0.0008$ | $0.7734\ [0.761, 0.786]$ | $0.7445$ | $0.1896$ | $0.014$ | $0.682\ (0.35)$ |
| **M3: Day-30 Lasso L1** | Course | $0.7786 \pm 0.0007$ | $0.7733\ [0.761, 0.785]$ | $0.7443$ | $0.1896$ | $0.014$ | $0.682\ (0.36)$ |
| **M4: Day-30 Ridge + Interactions** | Course | $0.7783 \pm 0.0007$ | $0.7734\ [0.761, 0.785]$ | $0.7445$ | $0.1896$ | $0.015$ | $0.682\ (0.34)$ |
| **M5: Day-30 Random Forest** | Beyond | $0.7875 \pm 0.0046$ | $0.7811\ [0.769, 0.793]$ | $0.7538$ | $0.1874$ | $0.031$ | $0.687\ (0.36)$ |
| **M7: Day-30 XGBoost (Optuna)** | Beyond | $0.7970 \pm 0.0026$ | $0.7902\ [0.779, 0.802]$ | $0.7679$ | $0.1821$ | $0.014$ | $0.690\ (0.35)$ |
| **M6: Day-30 LightGBM (Optuna)** | **Beyond** | **$0.7976 \pm 0.0019$** | **$0.7911\ [0.780, 0.803]$** | **$0.7685$** | **$0.1817$** | **$0.016$** | **$0.689\ (0.35)$** |

### Key Scientific Takeaways
1. **Predictive Lift & Statistical Significance:** Adding zero-leakage Day-30 behavior raises ROC-AUC by **+0.1665** over static demographics ($p < 0.001$), and Optuna-tuned LightGBM significantly outperforms the best regularized linear baseline (+0.0178 AUC, $p < 0.001$) with strong probability calibration ($\text{ECE} = 0.016$).
2. **Exact TreeSHAP Attribution:** Verified exact TreeSHAP (max additivity error $1.11 \times 10^{-14}$) shows **61.0%** of total model attribution stems from modifiable Day-30 behavior—led by early assignments (**31.9%**) and activity recency (**19.4%**) rather than static demographics (**23.6%**) or passive click categories (0.8%–2.7% each).
3. **Fairness Audit & Zero-Leakage Mitigation:** Under a single global cutoff ($\tau = 0.35$), passing students in the most deprived UK IMD decile (`0-10%`) suffer a **60.0%** false-positive rate vs. **20.8%** in the most affluent decile (`90-100%`) — a **39.2 pp gap** (4/5 ratio = `0.35`). Strictly train-OOF **Kamiran–Calders re-weighting** slashes this gap to **12.3 pp** (4/5 ratio = `0.73`) while holding F1 virtually constant (`0.689 → 0.686`).
4. **Robustness:** Results hold across full-cohort sensitivity (`all`, $N_{\text{test}} = 6{,}519$, LightGBM AUC = `0.8544`), 5-fold student-grouped CV (`0.7976 ± 0.0019`), 5 independent random seeds (`0.7906 ± 0.00039`), and strict forward temporal transfer (`2013B/J → unseen 2014B/J` students, $N_{\text{test}} = 14{,}248$, LightGBM AUC = `0.7683` vs. `0.6206` demographic baseline).

---

## Repository Structure

```text
dsa101-project/
├── Fun_Society_Final_Paper.pdf         # Final IEEE two-column research paper (6 pages)
├── Fun_Society_Final_Slides.pptx       # Final in-class presentation deck (9 slides)
├── run_all.py                          # One-command top-to-bottom reproduction & verification runner
├── requirements.txt                    # Python package specifications
├── README.md                           # Project documentation and reproduction guide
├── src/
│   ├── config.py                       # Shared paths, feature contracts & assert_no_leakage() guard
│   ├── verify_env.py                   # Environment, data integrity, split & SHAP smoke tests
│   ├── build_splits.py                 # Deterministic StratifiedGroupKFold (seed=42/43, 0 student overlap)
│   ├── 01_econometric_baselines.py     # Part 1: M1–M4 linear models, Statsmodels Logit ORs & Fig. 1
│   ├── 02_gbdt_models.py               # Part 2: M5–M7 Optuna tree ensembles, calibration, Fig. 2 & model bundle
│   ├── 03_shap_and_fairness.py         # Part 3: Exact TreeSHAP, IMD fairness audit, mitigation & Figs. 3–4
│   └── 04_robustness_and_ablation.py   # Part 4: Paired bootstrap tests, 4 robustness checks & ablations
├── paper/
│   ├── build_final_paper.py            # Programmatic IEEE two-column HTML5 -> PDF compiler from outputs/
│   └── Final_Presentation_Script.md    # English speaker script and Q&A guide for the final presentation
├── data/
│   ├── build_oulad_master.py           # Vectorized 7-table OULAD ETL -> zero-leakage Day-30 master CSV
│   ├── oulad_student_master.csv        # Prebuilt clean master table (32,593 x 58; included for quick repro)
│   └── Open University Learning Analytics Dataset/  # Raw OULAD metadata tables (see Data Note below)
├── outputs/                            # All reproduced metrics CSVs, 300-DPI PNG figures & model bundles
└── archive/
    ├── stage1_proposal/                # Historical Stage 1 Proposal documents & first-look figure
    └── stage2_checkpoint/              # Historical Stage 2 Checkpoint report, slides & scripts
```

---

## Quickstart & Full Reproduction

### 1. Environment Setup
```bash
git clone https://github.com/besim974/dsa101-project.git
cd dsa101-project
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproduce Every Number, Table, Figure & Paper PDF
```bash
# Full top-to-bottom reproduction (all models, Optuna tuning, TreeSHAP, fairness, ablations, PDF):
python run_all.py

# Fast verification of precomputed outputs + anti-leakage checks + paper PDF rebuild (~10s):
python run_all.py --verify-only
```

To run individual modules step-by-step:
```bash
python src/verify_env.py                 # 1. Verify packages, data integrity & zero-leakage guards
python src/build_splits.py               # 2. Generate deterministic student-grouped splits (outputs/splits.csv)
python src/01_econometric_baselines.py   # 3. Part 1: Econometric baselines, Odds Ratios & Fig. 1
python src/02_gbdt_models.py             # 4. Part 2: RF/LightGBM/XGBoost, Calibration, Fig. 2 & bundle
python src/03_shap_and_fairness.py       # 5. Part 3: TreeSHAP, Fairness Audit/Mitigation & Figs. 3–4
python src/04_robustness_and_ablation.py # 6. Part 4: Paired bootstrap tests, robustness & ablations
python paper/build_final_paper.py        # 7. Compile IEEE Fun_Society_Final_Paper.pdf from outputs/
```

---

## Traceability: Paper Tables & Figures → Code & Artifacts

| Paper Item | Generating Script | Output Artifact(s) |
| :--- | :--- | :--- |
| **Table I** (Day-30 Active Cohort Summary) | `data/build_oulad_master.py` | `data/oulad_student_master.csv` |
| **Table II** (Held-Out Model Benchmark M1–M7) | `src/01_econometric_baselines.py`, `src/02_gbdt_models.py` | `outputs/model_comparison_table.csv`, `outputs/gbdt_metrics.csv` |
| **Table III** (IMD Fairness Mitigation Trade-Off) | `src/03_shap_and_fairness.py` | `outputs/fairness_mitigation_comparison.csv`, `outputs/fairness_audit_by_subgroup.csv` |
| **Table IV** (Systematic Ablation & Robustness) | `src/04_robustness_and_ablation.py` | `outputs/ablation_study.csv`, `outputs/robustness_checks.csv`, `outputs/paired_significance_tests.csv` |
| **Fig. 1** (ROC Benchmark & Logit Odds Ratios) | `src/01_econometric_baselines.py` | `outputs/baseline_roc_and_odds.png`, `outputs/econometric_coefficients.csv` |
| **Fig. 2** (2×2 ROC, PR, Calibration & Confusion Matrix) | `src/02_gbdt_models.py` | `outputs/roc_pr_calibration.png`, `outputs/best_hyperparams.json` |
| **Fig. 3** (Exact TreeSHAP Global Attribution) | `src/03_shap_and_fairness.py` | `outputs/shap_summary_and_groups.png`, `outputs/shap_feature_importance.csv` |
| **Fig. 4** (IMD Subgroup Fairness Audit & Mitigation) | `src/03_shap_and_fairness.py` | `outputs/fairness_imd_and_mitigation.png` |
| **Local Waterfalls & Dependence Diagnostics** | `src/03_shap_and_fairness.py` | `outputs/shap_local_waterfalls.png`, `outputs/shap_dependence_interactions.png` |

---

## Data Note & Licence

- **Dataset:** Open University Learning Analytics Dataset (OULAD) — Kuzilek, Hlosta, & Zdrahal (2017), *Scientific Data* 4:170171, DOI: `10.1038/sdata.2017.171` (**CC BY 4.0**).
- **Large Raw File Exclusion:** `studentVle.csv` (~454 MB, 10.65M rows) exceeds GitHub's 100 MB file limit and is excluded via `.gitignore`. The clean processed master dataset (`data/oulad_student_master.csv`, 32,593 × 58) is committed directly to this repository so `python run_all.py` runs out of the box. To rebuild from raw OULAD logs, download `studentVle.csv` from [analyse.kmi.open.ac.uk/open_dataset](https://analyse.kmi.open.ac.uk/open_dataset), place it under `data/Open University Learning Analytics Dataset/studentVle.csv`, and run `python run_all.py --rebuild-master`.
