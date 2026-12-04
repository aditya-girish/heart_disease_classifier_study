# Heart Disease Models Across Hospitals

CS 184A/284A final project. We test whether heart disease classifiers trained at one
hospital still work at another, measuring discrimination (AUC) and calibration
(Brier score, Brier skill score).

**Team:** Avni Doshi & Aditya Girish

## Data
UCI Heart Disease data set: https://archive.ics.uci.edu/dataset/45/heart+disease
Four sites: Cleveland, Hungary, VA Long Beach, Switzerland. We use the original
per-site `processed.*.data` files (not the merged Kaggle version) so the site label
is preserved. This dataset is licensed under a Creative Commons Attribution 4.0 
International (CC BY 4.0) license.

## Setup
python -m src.run_all --quick # fast test run, about a minute

python -m src.run_all # final run with 1000 bootstrap resamples

## Files
README.md: this file, with the project overview, instructions, and a description of every file

requirements.txt: TBD

project.ipynb: TBD

data/raw/processed.cleveland.data: UCI Heart Disease records from the Cleveland Clinic

data/raw/processed.hungarian.data: UCI Heart Disease records from the Hungarian Institute of Cardiology

data/raw/processed.va.data: UCI Heart Disease records from the VA Medical Center, Long Beach

data/raw/processed.switzerland.data: UCI Heart Disease records from the Swiss hospitals (limitations discussion only)

src/__init__.py: empty file that makes src an importable Python package

src/data_loading.py: loads the four sites into one table, binarizes the label, and marks impossible zeros as missing

src/pipeline.py: leakage-safe preprocessing (impute, scale, one-hot encode) plus the logistic regression, kNN, and MLP models

src/metrics.py: AUC, Brier score, Brier skill score, and bootstrap confidence intervals

src/experiments.py: train-site by test-site experiments, within-site cross-validation, and AUC and Brier skill score heatmaps

src/shift_analysis.py: compares features across sites, trains a site classifier, compares per-site coefficients, and splits VA by missing data

src/recalibration.py: intercept-shift and Platt recalibration, and the experiment on how many local patients are needed

src/reliability.py: draws reliability diagrams before and after recalibrating Hungary to VA

src/run_all.py: runs every experiment end to end and writes all results and figures

results/cross_site_results.csv: AUC, Brier, and Brier skill score with 95% confidence intervals for every model and site pair

results/shift_smd.csv: standardized mean difference of each feature between pairs of sites

results/shift_site_classifier.csv: how well a model can tell which hospital a patient came from

results/shift_coefficients.csv: logistic regression coefficients fit separately at each site

results/shift_missingness_split.csv: VA calibration for patients with and without missing values

results/recalibration.csv: Brier skill score and AUC after recalibrating with 0, 10, 25, and 50 local patients

figures/auc_logreg.png: AUC heatmap for logistic regression (rows are train site, columns are test site)

figures/auc_knn.png: AUC heatmap for kNN

figures/auc_mlp.png: AUC heatmap for the neural network

figures/bss_test_ref_logreg.png: Brier skill score heatmap for logistic regression

figures/bss_test_ref_knn.png: Brier skill score heatmap for kNN

figures/bss_test_ref_mlp.png: Brier skill score heatmap for the neural network

figures/shift_smd.png: heatmap of feature differences between sites

figures/recalibration_bss.png: Brier skill score versus number of local patients, for every site pair

figures/reliability.png: reliability diagrams before and after recalibration