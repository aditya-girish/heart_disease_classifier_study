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
Create an environment and install the dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the quick check or the final experiment:

```bash
python -m src.run_all --quick  # fast test run
python -m src.run_all          # final run with 1000 bootstrap resamples
python -m unittest discover -s tests -v
```

## Understanding the Brier metrics

The **Brier score** is the mean squared error of the predicted probabilities, so
smaller is better (0 is perfect). The **Brier skill score (BSS)** is
`1 - model Brier / reference Brier`: 1 is perfect, 0 ties the reference, and a
negative value is worse than the reference.

`bss_test_ref` uses the test hospital's observed disease rate as the constant
reference. This is useful for retrospective comparisons across hospitals with
different prevalence, but it uses knowledge of the test outcomes. The results
also include `bss_train_ref`, which uses only the training hospital's disease
rate and is closer to the baseline available at deployment. The
`calibration_gap` column is observed prevalence minus mean predicted risk;
positive values mean average risk is under-predicted.

## Files
README.md: this file, with the project overview, instructions, and a description of every file

.gitignore: excludes the local virtual environment, Python caches, test caches, and Jupyter checkpoints

requirements.txt: Python package dependencies needed to run the project

project.ipynb: under-one-minute demonstration that loads the data, fits one cross-site model, summarizes the final results, and displays key figures

project.html: static export of project.ipynb with all outputs visible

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

tests/test_metrics.py: unit tests for the Brier metrics, calibration gap, and bootstrap validation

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
