# Diabetes Status Classification — Python & Streamlit

> **Educational prototype only.** This project classifies the dataset's recorded
> `diagnosed_diabetes` label. It is not a medical diagnosis, a clinically validated
> screening tool, or a prediction of future diabetes onset.

## Business problem

The project explores whether structured demographic, lifestyle, health-history,
and laboratory variables can be used to classify recorded diabetes status. The
intended business context is an exploratory analytics prototype that could help
a health-data team understand how a classification workflow is built and
evaluated. It must not be used to make individual care decisions.

## Project stages

1. Business problem formulation and measurable success criteria.
2. Dataset provenance, licence, suitability, and validation.
3. Data-quality assessment and reproducible cleaning.
4. Exploratory analysis and feature engineering.
5. Comparison of Decision Tree, Logistic Regression, and K-Nearest Neighbours.
6. Cross-validation, hyperparameter search, and held-out evaluation.
7. Streamlit deployment from this GitHub repository.

## Dataset and licence — action required

The supplied workbook contains 250,000 rows and 31 original columns. The files
provided to this project do **not** establish the original public dataset URL,
publisher, licence, or permission to redistribute. Add the verified source URL,
dataset title/version, access date, licence name and terms here before submission.
Do not claim the dataset is publicly licensed until this is checked.

Place the source workbook at `data/unclean 250 1.xlsx`. The workbook is excluded
from Git by `.gitignore`; if the dataset licence allows redistribution and the
file is below GitHub's 100 MB limit, the team may decide whether to publish it.
Otherwise, provide an official download link and instructions.

## Dataset-size requirement discrepancy

The two supplied assessment documents differ:
- The Final Project Assessment Brief specifies approximately **500,000 rows and
  25 relevant columns** (Section 4, page 2; Section 6, page 3).
- The Student Project Description specifies **at least 200,000 rows and 20
  relevant columns** (Dataset Selection Guidelines, page 4).

The supplied original workbook has 250,000 rows and 31 columns. It meets the
student project document's threshold but not the stricter assessment-brief
threshold. Confirm the applicable threshold with the instructor and document
the approval.

## Repository structure

```text
.
├── app/
│   └── app.py
├── data/
│   └── README.md
├── docs/
│   └── DATASET_SOURCE_TEMPLATE.md
├── models/
│   └── README.md
├── notebooks/
│   ├── 01_data_preparation_original.ipynb
│   └── 02_modeling_original.ipynb
├── reports/
│   └── group_project_report.docx
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   └── train_model.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup and run locally

Use Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

1. Put the original Excel workbook in `data/unclean 250 1.xlsx`.
2. Prepare the dataset:

```bash
python -m src.data_prep
```

3. Train, compare, tune and evaluate the models:

```bash
python -m src.train_model
```

4. Run Streamlit:

```bash
streamlit run app/app.py
```

The training step creates model artifacts under `models/`. They are excluded
from Git by default; decide whether to publish the artifact only after checking
repository size and sharing permissions.

## Modelling approach

The supplied modelling notebook compares:
- Decision Tree (tree-based, no feature scaling required);
- Logistic Regression (linear classifier, benefits from standardisation);
- K-Nearest Neighbours (distance-based classifier, benefits from standardisation).

The training script uses a stratified 80/20 development/test split, five-fold
stratified cross-validation, F1-based grid search, and a final held-out test
evaluation using accuracy, precision, recall, F1, ROC-AUC, and a confusion matrix.
The test set is kept separate from model selection.

The current modelling design includes fasting glucose, post-meal glucose and
HbA1c to classify an already-recorded diabetes label. This is a retrospective
classification task, not prospective risk prediction. The team should discuss
the possibility that the target label is closely related to these laboratory
measurements and validate the intended use with the instructor.

## Current results

No metric values are stated here because the supplied notebooks contain code
but no saved execution outputs. Run the training script and report the values
from `models/test_metrics.json` and `models/cross_validation_comparison.csv`.
Do not invent or estimate results.

## Streamlit Community Cloud deployment

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud and connect the GitHub repository.
3. Set the main file path to `app/app.py`.
4. Ensure the trained model artifact is available to the deployed app. If model
   files are not committed, add a secure and permitted artifact-download step
   or use an approved model-storage solution.
5. Deploy and test the public URL with valid and invalid inputs.
6. Add the live URL to this README and the group report.

## Team and contribution information

Add team member names, GitHub usernames, and actual responsibilities. Each
member should make regular, meaningful commits. Do not claim commits or tasks
that have not occurred.

## AI-use disclosure

The assessment requires a list of AI tools used and how they were used. Update
this section honestly to reflect actual use, including any AI assistance with
drafting, debugging, code generation, or review, and follow the instructor's
disclosure requirements.

## Limitations and responsible use

- The dataset's source and licence have not yet been verified from the supplied
  files.
- The dataset size does not meet the 500,000-row requirement in the separate
  assessment brief.
- The notebook's target is recorded diagnosis, and laboratory values are model
  predictors; this limits claims about future risk prediction.
- Dataset representativeness, measurement quality, class imbalance, and possible
  demographic bias require further analysis.
- The model is not clinically validated and must not be used for diagnosis or
  treatment decisions.
- Monitor performance and data drift before any real-world operational use.
