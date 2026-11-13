# Phase 1 — Software Defect Severity Prediction

This project studies the prediction of software defect severity using Java classes from 17 PROMISE project versions. The dataset contains 6,325 classes.

## Severity Labels

Each class belongs to one of three categories:

- `HEALTHY`: 0 bugs
- `SLIGHTLY_DEFECTED`: 1–2 bugs
- `SERIOUSLY_DEFECTED`: more than 2 bugs

## Feature Configurations

Four configurations are used in the experiments:

1. **Basic:** 20 traditional metrics.
2. **New:** 10 proposed metrics.
3. **Selected:** 20 traditional metrics and 6 selected proposed metrics (TI, PE, NE, PrE, DEx, ER).
4. **Full:** All 30 metrics.

The columns `bug_count`, `class_name`, `project_version`, and `severity_label` are not used as model inputs. The `bug_count` column is only used to create the severity labels and for data checking.

## Requirements

Python 3.10 or later is required.

Install the necessary libraries with:

```bash
python -m pip install pandas numpy scikit-learn scipy matplotlib openpyxl
```

## Data Preparation

The preparation script extracts the original dataset, processes the project versions, creates the severity labels, and generates the four CSV files.

Run:

```bash
python src/prepare_data.py --zip "path/to/bug_not_binarized.zip" --output prepared_data
```

The prepared files are saved in `prepared_data/`.

## Running the Experiments

After preparing the data, run:

```bash
python src/run_experiments.py
```

The experiments use a Logistic Regression classifier with the One-vs-Rest strategy and stratified 10-fold cross-validation. The same folds are used for all four configurations.

Missing values are replaced by the median, and the features are scaled using `StandardScaler`. Both operations are performed inside the scikit-learn pipeline and fitted only on the training data of each fold.

The reports are saved in `results/reports/`, and the figures are saved in `results/figures/`.

## Statistical Analyses

Three statistical analyses are included:

- **Bootstrap:** 95% percentile confidence intervals for AUC-OVR, macro-F1, and Accuracy, using 1,000 bootstrap samples.
- **Mann–Whitney U:** One One-vs-Rest test for each severity class. It compares the predicted probabilities for observations belonging to the class with those of the other two classes. The one-sided alternative is `greater`, and the p-values are corrected using the Holm method within each configuration.
- **Wilcoxon signed-rank:** Paired comparisons of fold-wise AUC-OVR and macro-F1 scores between Basic and each of the other three configurations. The p-values are corrected using the Holm method separately for each metric.

## Data Information

The proposed and full source files contained 9 missing bug labels. These labels were recovered by matching the fully qualified class names with the corresponding entries in `basic_dataset`.

The final dataset contains 6,325 classes, distributed as follows:

- HEALTHY: 3,693
- SLIGHTLY_DEFECTED: 2,089
- SERIOUSLY_DEFECTED: 543

The prepared CSV files are saved locally in `prepared_data/`. The original dataset archive is used by the preparation script.