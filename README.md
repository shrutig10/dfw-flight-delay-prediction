# Predicting Arrival Delays for Flights Departing DFW

This project predicts whether a domestic flight departing Dallas/Fort
Worth International Airport (DFW) will arrive at least 15 minutes late.
Predictors are restricted to information intended to be available before
scheduled departure.

The analysis compares a dummy baseline, logistic regression, a decision
tree, random forest, and histogram gradient boosting. It includes
chronological tuning, feature-group ablations, threshold selection,
held-out evaluation, and error analysis.

## Dataset

Source: Bureau of Transportation Statistics, Reporting Carrier
On-Time Performance.

https://www.transtats.bts.gov/PREZIP/

- Period: October 2025–September 2026
- Population: reported domestic flights with DFW as the origin
- DFW records: 313,525
- Canceled flights excluded: 7,824
- Additional diverted flights excluded: 979
- Eligible classification records: 304,722
- Target: `ArrDel15`, where 1 indicates arrival at least 15 minutes late

Raw and processed datasets are not included in the repository.
Internet access is required to download the monthly archives.

## Installation

From the project root, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

In VS Code, select this environment as both the Python interpreter and
the Jupyter notebook kernel.

## Reproducing the Analysis

Run these commands from the project root:

```bash
python src/download_data.py
python src/prepare_data.py
```

The downloader obtains 12 monthly ZIP archives and skips existing
archives that pass validation. The preparation script reads the files
in chunks, retains DFW departures, and saves a combined Parquet file.

Next, open and execute these notebooks in order, restarting the kernel
and running all cells in each notebook:

1. `notebooks/01_data_audit.ipynb`
   - Inspects source records and validates labels.
   - Documents eligibility exclusions.
   - Creates chronological training, validation, and test files.
2. `notebooks/02_exploratory_analysis.ipynb`
   - Examines training-data quality, distributions, and relationships.
   - Saves EDA tables and figures.
3. `notebooks/03_modeling.ipynb`
   - Constructs predictors and compares initial models.
   - Tunes hyperparameters using chronological folds.
   - Selects a model and classification threshold using validation data.
   - Runs feature ablations and final test evaluation.
   - Produces error analyses and bootstrap uncertainty estimates.

No paid services or API keys are required.

## Evaluation Design

| Partition | Period | Flights |
|---|---|---:|
| Training | October 2025–May 2026 | 196,883 |
| Validation | June–July 2026 | 54,577 |
| Test | August–September 2026 | 53,262 |

Hyperparameter searches evaluate eight configurations per learned model
family using three expanding chronological folds within training data.
Preprocessing is fitted separately within each fold.

Average precision (AP) is the primary selection metric. The selected
model's threshold maximizes validation F1. The model remains fitted on
training data only, and the test set is not used to revise its settings.

Random seed 42 is used where applicable. Uncertainty estimates use
500 day-cluster bootstrap samples.

## Main Results

The selected random forest achieved:

- Test ROC-AUC: approximately 0.688
- Test average precision: approximately 0.417
- Precision: approximately 0.352
- Recall: approximately 0.771
- F1: approximately 0.483

Classification metrics use the validation-selected threshold of
approximately 0.2267. The exact threshold is saved in
`configs/final_model_configuration.json`.

The operating point detects many delayed flights but generates frequent
false alarms. Results do not establish readiness for operational use.

## Output Locations

- `data/raw/`: downloaded monthly ZIP archives
- `data/processed/`: prepared data, partitions, and test predictions
- `results/tables/`: audit summaries, comparisons, and evaluation results
- `results/figures/`: EDA and model-evaluation figures
- `configs/`: search spaces and selected model configuration

Key outputs include:

- `results/tables/eligibility_summary.csv`
- `results/tables/split_summary.csv`
- `results/tables/tuning_summary.csv`
- `results/tables/feature_group_ablations.csv`
- `results/tables/final_test_results.csv`
- `results/tables/test_uncertainty_intervals.csv`

## Limitations

The study covers one airport and one annual cycle. Canceled and diverted
flights are outside the classification task. Predictors omit weather
forecasts and real-time operational information, and performance varies
across flight groups.

The validation-selected threshold favors recall over precision.
Bootstrap intervals describe test-period variation conditional on the
fitted model and do not include training uncertainty.

## Sources and Assistance

Flight records and field definitions are provided by BTS. Models,
preprocessing, search, and evaluation use scikit-learn implementations.
Data processing uses pandas and NumPy; visualization uses Matplotlib
and seaborn; Parquet storage uses PyArrow.

ChatGPT assisted with planning, explanations, code drafting and debugging,
interpretation, and report wording. The author reviewed and adapted
the assistance, executed the experiments, and checked reported outputs.