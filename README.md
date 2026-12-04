# Heart Disease Models Across Hospitals

**CS 184A/284A Final Project, Group 21**

**Team:** Avni Doshi and Aditya Girish

Can a heart-disease classifier trained at one hospital make reliable predictions
at another? This project evaluates how three standard machine-learning models
transport across hospitals, with separate attention to:

- **Discrimination:** Can the model rank higher-risk patients correctly?
- **Calibration:** Do its predicted probabilities match the observed risk?

The study uses the original hospital-specific files from the
[UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).
Preserving hospital identity lets us measure a deployment problem that a random
train/test split of the combined dataset would hide.

## Project overview

We compare logistic regression, k-nearest neighbors (kNN), and a small
multilayer perceptron (MLP) across Cleveland, Hungary, and VA Long Beach.
For every model, we evaluate all nine train-site/test-site combinations:

- Diagonal comparisons use repeated stratified cross-validation within one site.
- Off-diagonal comparisons train at one hospital and test at another.
- All preprocessing is fitted using training data only.
- Final uncertainty estimates use 1,000 bootstrap resamples.

We also investigate why performance changes across sites by comparing feature
distributions, training hospital-identification classifiers, examining
site-specific logistic-regression coefficients, splitting VA patients by
missingness, and testing local probability recalibration.

## Key findings

- **Hospital populations differ substantially.** A cross-validated classifier
  distinguishes every hospital pair with AUC between 0.907 and 0.912.
- **Discrimination can survive while calibration fails.** Logistic regression
  trained on Hungary and evaluated on VA has AUC 0.760, but BSS -0.021 and a
  calibration gap of 0.142, meaning it substantially under-predicts average risk.
- **Logistic regression is the most robust model overall.** Its mean cross-site
  BSS is 0.269, compared with 0.068 for kNN and 0.056 for the MLP.
- **Small local samples can improve calibration, but results are unstable.**
  For Hungary to VA, intercept recalibration with 50 local patients increases
  mean BSS from approximately -0.020 to 0.162 without changing AUC.
- **External validation matters.** Within-site performance alone does not reveal
  whether predicted probabilities remain trustworthy at another hospital.

## Representative results

| Logistic-regression AUC | Logistic-regression Brier skill score |
| --- | --- |
| ![AUC heatmap across training and test hospitals](figures/auc_logreg.png) | ![Brier skill score heatmap across training and test hospitals](figures/bss_test_ref_logreg.png) |

![Brier skill score before and after local recalibration](figures/recalibration_bss.png)

## Metrics

| Metric | Direction | Interpretation |
| --- | --- | --- |
| ROC-AUC | Higher is better | Measures ranking or discrimination. |
| Brier score | Lower is better | Mean squared error of predicted probabilities; 0 is perfect. |
| Brier skill score (BSS) | Higher is better | 1 is perfect, 0 ties the reference forecast, and a negative value is worse than the reference. |
| Calibration gap | Closer to 0 is better | Observed prevalence minus mean predicted risk; positive values indicate under-prediction. |

BSS is calculated as:

    BSS = 1 - model Brier score / reference Brier score

The results include two reference choices:

- **bss_test_ref** uses the test hospital's observed prevalence. It is useful for
  retrospective comparisons across hospitals, but it uses test outcomes.
- **bss_train_ref** uses the training hospital's prevalence and is closer to the
  constant baseline available at deployment.

## Data

| Site | Patients | Disease prevalence | Role |
| --- | ---: | ---: | --- |
| Cleveland | 303 | 0.459 | Main experiment |
| Hungary | 294 | 0.361 | Main experiment |
| VA Long Beach | 200 | 0.745 | Main experiment |
| Switzerland | 123 | 0.935 | Limitations analysis only |

Switzerland is excluded from the main train/test matrix because its extreme
class imbalance leaves too few negative cases for stable AUC estimation. The
four raw data files total approximately 40 KB, well below the submission limit.

The dataset is distributed under the
[Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).

## Workflow

    data/raw/
        |
        v
    src/data_loading.py
        |
        v
    src/pipeline.py
        |
        +--> src/experiments.py
        +--> src/shift_analysis.py
        +--> src/recalibration.py
        +--> src/reliability.py
        |
        v
    results/*.csv and figures/*.png
        |
        v
    project.ipynb and project.html

The src/run_all.py entry point runs the full experimental workflow.

## Quick start

Python 3.10 or newer is recommended.

Create and activate a virtual environment:

~~~bash
python -m venv .venv
~~~

On Windows:

~~~powershell
.venv\Scripts\activate
~~~

On macOS or Linux:

~~~bash
source .venv/bin/activate
~~~

Install the dependencies:

~~~bash
python -m pip install -r requirements.txt
~~~

### Open the demonstration

The executed notebook demonstrates the project in under one minute:

~~~bash
jupyter notebook project.ipynb
~~~

Open project.html in a browser to view the same notebook with saved outputs
without running Python.

### Run the experiments

~~~bash
# Faster verification run with 100 bootstrap resamples
python -m src.run_all --quick

# Final experiment with 1,000 bootstrap resamples
python -m src.run_all

# Unit tests
python -m unittest discover -s tests -v
~~~

The full final experiment takes several minutes. The submitted demonstration
notebook loads the saved final results and fits one representative model live so
that it remains under the one-minute course limit.

## Reproducibility safeguards

- Preprocessing is fitted only on training data.
- Within-site evaluation uses out-of-fold predictions, while cross-site models
  never use target-site outcomes during training.
- Random seeds are fixed, and recalibration patients are kept separate from
  evaluation patients.

## Repository contents

### Root files

| File | Description |
| --- | --- |
| README.md | Project overview, findings, instructions, and file inventory. |
| .gitignore | Excludes the virtual environment, Python caches, test caches, and Jupyter checkpoints. |
| requirements.txt | Python package dependencies needed to run the project. |
| project.ipynb | Executed, under-one-minute demonstration of the data, one live cross-site model, final results, and key figures. |
| project.html | Static export of project.ipynb with all code and outputs visible. |

### Data

| File | Description |
| --- | --- |
| data/raw/processed.cleveland.data | UCI Heart Disease records from Cleveland Clinic. |
| data/raw/processed.hungarian.data | UCI Heart Disease records from the Hungarian Institute of Cardiology. |
| data/raw/processed.va.data | UCI Heart Disease records from VA Medical Center Long Beach. |
| data/raw/processed.switzerland.data | Swiss hospital records retained for limitations analysis. |

### Source code

| File | Description |
| --- | --- |
| src/__init__.py | Makes src an importable Python package. |
| src/data_loading.py | Loads all four sites, binarizes the outcome, and marks impossible zeros as missing. |
| src/pipeline.py | Defines leakage-safe preprocessing and the logistic-regression, kNN, and MLP pipelines. |
| src/metrics.py | Implements AUC, Brier score, BSS, calibration gap, and bootstrap confidence intervals. |
| src/experiments.py | Runs the train-site/test-site experiment, within-site cross-validation, and AUC/BSS heatmaps. |
| src/shift_analysis.py | Compares feature distributions, identifies hospitals, examines coefficients, and analyzes VA missingness. |
| src/recalibration.py | Evaluates intercept and Platt recalibration using small target-site samples. |
| src/reliability.py | Creates reliability diagrams before and after recalibration. |
| src/run_all.py | Runs the full workflow and writes all result tables and figures. |

### Tests

| File | Description |
| --- | --- |
| tests/test_metrics.py | Unit tests for Brier metrics, calibration gap, and bootstrap validation. |

### Results

| File | Description |
| --- | --- |
| results/cross_site_results.csv | AUC, Brier, BSS, calibration, and 95% bootstrap intervals for all model/site combinations. |
| results/shift_smd.csv | Standardized mean differences for features across hospital pairs. |
| results/shift_site_classifier.csv | Cross-validated AUC for predicting which hospital a patient came from. |
| results/shift_coefficients.csv | Logistic-regression coefficients fitted separately at each hospital. |
| results/shift_missingness_split.csv | VA performance split by whether patients have missing input features. |
| results/recalibration.csv | AUC and BSS after recalibration with 0, 10, 25, or 50 local patients. |

### Figures

| File | Description |
| --- | --- |
| figures/auc_logreg.png | Logistic-regression AUC heatmap. |
| figures/auc_knn.png | kNN AUC heatmap. |
| figures/auc_mlp.png | MLP AUC heatmap. |
| figures/bss_test_ref_logreg.png | Logistic-regression BSS heatmap. |
| figures/bss_test_ref_knn.png | kNN BSS heatmap. |
| figures/bss_test_ref_mlp.png | MLP BSS heatmap. |
| figures/shift_smd.png | Feature-shift heatmap using standardized mean differences. |
| figures/recalibration_bss.png | BSS versus local recalibration sample size, with variability bands. |
| figures/reliability.png | Reliability diagrams before and after recalibration. |
