# Student dropout & academic success prediction

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/dropout-prediction/blob/main/notebooks/01_full_pipeline_colab.ipynb)

Code for a cost-sensitive soft-voting ensemble (LightGBM, CatBoost, XGBoost, ExtraTrees; 18 engineered features) that predicts **Dropout / Enrolled / Graduate** on the UCI dataset 697 (4,424 students, 36 predictors), and for its direct comparison with Islam et al. (2025), *Telematics and Informatics Reports* 18, 100203 (XGBoost, accuracy ≈ 0.83).

> Replace `YOUR-USERNAME` in this file and in both notebooks after you create the GitHub repository.

## Main findings (all numbers regenerate from the code)

| Evaluation | Result |
|---|---|
| Baseline's own protocol (IQR clipping, top-20 features and SMOTE on all data *before* the split) | the proposed shallow ensemble scores 0.824; Islam et al. report ≈ 0.83; a higher-capacity top-3 ensemble reaches 0.8495 |
| Same pipeline but leakage-free (split first, everything fitted on the training part) | SMOTE-before-split inflates baseline accuracy by 0.074 and Enrolled F1 by 0.332 |
| Leakage-free, 15 CV folds, same splits | proposed model (v2) beats Islam's pipeline: accuracy 0.783 vs 0.764 (+0.019), macro-F1 +0.027, won 15 of 15 folds (Nadeau–Bengio test) |
| Enrolled class (17.9 % of students) | balanced class weights (v1) raise Enrolled recall by 0.147 |

v2 uses square-root class weights, w_c = (n / (K·n_c))^0.5; it was chosen after seeing hold-out results, so its gains may be slightly optimistic. An ablation shows that a single boosted model captures most of the gain.

## Quick start on Google Colab

1. Push this folder to GitHub (see below).
2. Open `notebooks/01_full_pipeline_colab.ipynb` in Colab (use the badge above), set your user name in the first cell and run the cells in order. Start with the *smoke test* (`--fast`); the full run takes hours, and results can be saved to Google Drive.
3. `notebooks/02_bert_baseline_colab.ipynb` needs a GPU runtime (T4) and runs the BERT baseline.

## Run locally

```bash
pip install -r requirements.txt
python src/download_data.py          # only if data/data.csv is missing
python src/run_all.py --fast         # quick test
python src/run_all.py                # full run, writes results/, figures/, paper_figures/
```

Optional environment variables: `DATA_PATH`, `RESULTS_DIR` (figures go to its parent folder), `N_JOBS`. `requirements-frozen.txt` lists the exact versions used for the paper.

## Repository layout

```
data/                 data.csv (UCI 697, CC BY 4.0) + source note
src/
  common.py             data loading, IQR clipping, 18 engineered features, models, soft vote, metrics, Nadeau–Bengio test
  run_all.py            runs the 11 stages below in order
  run_protocol_a.py     1  Islam et al. protocol (SMOTE before split, leaky), 10 seeds
  run_protocol_b.py     2  second published protocol, 30 random splits
  run_protocol_c.py     3  EXPLORATORY (not used for the manuscript tables): earlier 5x2 CV with 36 raw features, Optuna
  run_paper3_compare.py 4  proposed model v1 / v2 vs the JEECOM paper models (leakage-free)
  run_islam_fair.py     5  Islam pipeline run without leakage on the same 11 hold-outs and 15 CV folds
  run_ablation.py       6  single learners and raw-feature ensemble
  run_protocol_a_v2.py  7  proposed model under the baseline's own protocol
  stats_islam.py        8  paired and Nadeau–Bengio tests
  holdout_artifacts.py  9  seed-42 hold-out probabilities, SHAP values, subgroup metrics
  make_figures.py       10 figures 1–9
  make_paper_figures.py 11 the 11 manuscript figures
  run_timing.py            training and prediction times per fold (manuscript Section 4.7, timing table)
  run_shap_check.py        LightGBM-member SHAP vs ensemble-level SHAP (manuscript Section 3.4)
  run_bert.py           BERT baseline (GPU): each student written as a sentence, fine-tuned and compared (McNemar, bootstrap)
  download_data.py      fetch the dataset from UCI
external_validation/  same method on two other datasets (see its README)
notebooks/            Colab notebooks
results/              CSV/JSON behind every table in the manuscript
figures/, paper_figures/   PNG (300 dpi) + PDF
```

## Which script produces which manuscript result

The manuscript reports the **15-fold leakage-aware comparison** (repeated stratified 5-fold CV x 3, random_state 42, 54 features = 36 raw + 18 engineered, all four members with the same class weights). These come from:

| Manuscript result | Script | Output |
|---|---|---|
| Proposed v1 / v2, 15 folds and 11 hold-outs | `run_paper3_compare.py` | `results/paper3_all.csv` |
| Benchmark (Islam et al. pipeline without leakage), same folds | `run_islam_fair.py` | `results/islam_fair_all.csv` |
| Nadeau–Bengio tests (v2 vs benchmark: accuracy p = 0.002, macro-F1 p = 0.001) | `stats_islam.py` | `results/islam_fair_tests.csv` |
| Ablation | `run_ablation.py` | `results/ablation_all.csv` |
| Leaky reconstruction (Protocol A) | `run_protocol_a.py`, `run_protocol_a_v2.py` | `results/protocolA_*.csv` |
| SHAP, permutation importance, subgroups (seed-42 hold-out) | `holdout_artifacts.py` | `results/shap_v2_*`, `results/fairness_v2.csv` |
| Computational cost | `run_timing.py` | `results/timing_*.csv` |
| SHAP of the LightGBM member vs the ensemble | `run_shap_check.py` | `results/shap_check_*.csv` |
| Calibration: Brier score, log loss, ECE (Section 4.8, Table 15) | `run_calibration.py` | `results/calibration_folds.csv`, `results/calibration_oof_repeat1.csv` |
| Reliability diagram (Fig. 9) | `make_calibration_figure.py` | `results/fig_calibration.png` |
| Ensemble without class weights, 15 folds (Table 10, rows 3–4) | `run_unweighted.py` | `results/unweighted_cv.csv` |

`run_protocol_c.py` is an earlier exploratory run (5x2 CV, 36 raw features, square-root weights for LightGBM only, balanced weights for the other members). Its numbers (`results/protocolC_*`) are **not** the ones in the manuscript and should not be compared with them.

The engineered feature `no_sem2_activity` is 0 for all 4,424 students in this dataset (no student has first-semester enrolments without second-semester enrolments), so it has no effect here; it is kept for other cohorts.

## Evaluation protocols

- **A – baseline's own (leaky):** IQR clipping, top-20 feature selection and SMOTE on the full data, then Min-Max scaling and the split.
- **C – leakage-free:** split first; clipping, feature selection, scaling, class weights and tuning use the training part only. All headline claims use this protocol.
- Significance: paired t-test over seeds or hold-outs; Nadeau–Bengio corrected t-test (n_test/n_train = 0.25) for the 15 repeated-CV folds. p-values are not adjusted for multiple comparisons.

## Put it on GitHub

```bash
cd dropout-prediction
git init && git add . && git commit -m "Dropout prediction: code, data, results and Colab notebooks"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/dropout-prediction.git
git push -u origin main
```

## Data and licence

Data: Realinho, V., Machado, J., Baptista, L., Martins, M.V. (2022). Predicting student dropout and academic success. *Data* 7(11), 146. https://doi.org/10.3390/data7110146 (CC BY 4.0). Code: MIT (`LICENSE`; fill in the author names).
