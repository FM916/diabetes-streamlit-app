"""Compare, tune, evaluate, and save the diabetes classification pipeline."""
from pathlib import Path
import json
import joblib
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate, GridSearchCV
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "clean_diabetes.xlsx"
MODEL_DIR = ROOT / "models"
TARGET = "diagnosed_diabetes"
SEED = 42

RAW_NUMERIC = [
    "age", "alcohol_consumption_per_week", "physical_activity_minutes_per_week",
    "diet_score", "sleep_hours_per_day", "screen_time_hours_per_day",
    "family_history_diabetes", "hypertension_history", "cardiovascular_history",
    "bmi", "waist_to_hip_ratio", "systolic_bp", "diastolic_bp", "heart_rate",
]
NUMERIC = RAW_NUMERIC + [
    "pulse_pressure", "activity_to_screen_ratio",
    "glucose_fasting", "glucose_postprandial", "hba1c",
]
CATEGORICAL = ["smoking_status"]
FEATURES = NUMERIC + CATEGORICAL

def make_preprocessors():
    numeric_scaled = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    numeric_tree = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    scaled = ColumnTransformer([
        ("numeric", numeric_scaled, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    tree = ColumnTransformer([
        ("numeric", numeric_tree, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return scaled, tree

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Run `python -m src.data_prep` first.")
    df = pd.read_excel(DATA_PATH)
    required = set(FEATURES + [TARGET])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cleaned dataset is missing columns: {missing}")

    X, y = df[FEATURES].copy(), df[TARGET].astype(int)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scaled_pre, tree_pre = make_preprocessors()

    candidates = {
        "Decision Tree": Pipeline([
            ("preprocess", tree_pre),
            ("model", DecisionTreeClassifier(random_state=SEED)),
        ]),
        "Logistic Regression": Pipeline([
            ("preprocess", scaled_pre),
            ("model", LogisticRegression(max_iter=1500, random_state=SEED)),
        ]),
        "KNN": Pipeline([
            ("preprocess", scaled_pre),
            ("model", KNeighborsClassifier()),
        ]),
    }

    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_rows = []
    for name, estimator in candidates.items():
        scores = cross_validate(
            estimator, X_dev, y_dev, cv=cv, scoring=scoring,
            return_train_score=False, n_jobs=-1
        )
        cv_rows.append({
            "model": name,
            **{metric: float(scores[f"test_{metric}"].mean()) for metric in scoring},
            "accuracy_sd": float(scores["test_accuracy"].std(ddof=1)),
        })
    comparison = pd.DataFrame(cv_rows).sort_values(
        ["f1", "roc_auc"], ascending=False
    )
    comparison.to_csv(MODEL_DIR / "cross_validation_comparison.csv", index=False)

    # Tune each candidate using a documented, deliberately bounded search.
    search_spaces = {
        "Decision Tree": {
            "model__max_depth": [4, 6, 8, None],
            "model__min_samples_leaf": [25, 50, 100],
            "model__class_weight": [None, "balanced"],
        },
        "Logistic Regression": {
            "model__C": [0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        },
        "KNN": {
            "model__n_neighbors": [5, 15, 25],
            "model__weights": ["uniform", "distance"],
        },
    }

    tuned = {}
    tuning_rows = []
    for name, estimator in candidates.items():
        search = GridSearchCV(
            estimator, search_spaces[name], scoring="f1",
            cv=cv, n_jobs=-1, refit=True
        )
        search.fit(X_dev, y_dev)
        tuned[name] = search.best_estimator_
        tuning_rows.append({
            "model": name,
            "best_cv_f1": float(search.best_score_),
            "best_params": search.best_params_,
        })
    (MODEL_DIR / "tuning_results.json").write_text(
        json.dumps(tuning_rows, indent=2, default=str), encoding="utf-8"
    )

    # Select on development cross-validation only; preserve the test set for one final evaluation.
    selected_name = max(
        tuned,
        key=lambda name: next(r["best_cv_f1"] for r in tuning_rows if r["model"] == name)
    )
    final_model = tuned[selected_name]
    final_model.fit(X_dev, y_dev)
    predictions = final_model.predict(X_test)
    probabilities = final_model.predict_proba(X_test)[:, 1]

    results = {
        "selected_model": selected_name,
        "test_rows": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "majority_class_baseline_accuracy": float(
            (y_test == y_dev.mode().iloc[0]).mean()
        ),
    }
    (MODEL_DIR / "test_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    joblib.dump(final_model, MODEL_DIR / "diabetes_model.joblib")
    metadata = {
        "model": selected_name,
        "sklearn_version": sklearn.__version__,
        "target": TARGET,
        "features": FEATURES,
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "interpretation": (
            "Classifies recorded diabetes status using the supplied dataset features. "
            "This is not a validated prospective screening or diagnostic tool."
        ),
    }
    (MODEL_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(comparison.to_string(index=False))
    print(json.dumps(results, indent=2))
    print(f"Saved model to {MODEL_DIR / 'diabetes_model.joblib'}")

if __name__ == "__main__":
    MODEL_DIR.mkdir(exist_ok=True)
    main()
