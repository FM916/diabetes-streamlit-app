"""Reproducible preparation for the supplied diabetes workbook."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
INPUT_PATH = DATA_DIR / "unclean 250 1.xlsx"
OUTPUT_PATH = DATA_DIR / "clean_diabetes.xlsx"

def load_raw(path: Path = INPUT_PATH) -> pd.DataFrame:
    """Read the first worksheet of the source workbook."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Place the supplied source workbook "
            "in the data/ folder using the expected filename."
        )
    return pd.read_excel(path, sheet_name=0)

def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the documented cleaning rules and return data plus audit counts."""
    required = {
        "gender", "smoking_status", "physical_activity_minutes_per_week",
        "systolic_bp", "diastolic_bp", "screen_time_hours_per_day",
        "diagnosed_diabetes"
    }
    missing_cols = sorted(required - set(raw.columns))
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    audit = {
        "input_rows": int(len(raw)),
        "input_columns": int(raw.shape[1]),
        "missing_cells_before": int(raw.isna().sum().sum()),
        "duplicate_rows_before": int(raw.duplicated().sum()),
    }

    clean = raw.drop_duplicates().copy()
    audit["rows_after_duplicate_removal"] = int(len(clean))

    clean["gender"] = clean["gender"].replace({"M": "Male", "F": "Female"})
    clean["smoking_status"] = clean["smoking_status"].astype("string").str.strip().str.lower()

    before = len(clean)
    clean = clean.dropna()
    audit["rows_removed_for_missing_values"] = int(before - len(clean))

    activity = "physical_activity_minutes_per_week"
    before = len(clean)
    clean = clean.loc[pd.to_numeric(clean[activity], errors="coerce").ge(0)].copy()
    audit["rows_removed_for_negative_activity"] = int(before - len(clean))

    before = len(clean)
    clean = clean.loc[
        pd.to_numeric(clean["systolic_bp"], errors="coerce") >=
        pd.to_numeric(clean["diastolic_bp"], errors="coerce")
    ].copy()
    audit["rows_removed_for_conflicting_blood_pressure"] = int(before - len(clean))

    before = len(clean)
    clean = clean.loc[clean["gender"].isin(["Female", "Male"])].copy()
    audit["rows_removed_by_gender_filter"] = int(before - len(clean))

    clean["pulse_pressure"] = clean["systolic_bp"] - clean["diastolic_bp"]
    weekly_screen_minutes = clean["screen_time_hours_per_day"] * 7 * 60
    clean["activity_to_screen_ratio"] = (
        clean[activity] / weekly_screen_minutes.where(weekly_screen_minutes.ne(0))
    )

    audit["output_rows"] = int(len(clean))
    audit["output_columns"] = int(clean.shape[1])
    audit["missing_cells_after"] = int(clean.isna().sum().sum())
    audit["duplicate_rows_after"] = int(clean.duplicated().sum())
    audit["target_counts"] = {
        str(k): int(v) for k, v in clean["diagnosed_diabetes"].value_counts(dropna=False).items()
    }
    return clean, audit

def main():
    DATA_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    clean, audit = prepare_data(raw)
    clean.to_excel(OUTPUT_PATH, index=False)
    audit_path = DATA_DIR / "cleaning_audit.json"
    import json
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved: {OUTPUT_PATH}")
    print(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
