"""
preprocess.py
-------------
Phase 2 (Data Cleaning) + Phase 4 (Feature Engineering).

Run directly to produce a cleaned CSV at data/student_performance_clean.csv,
or import `run_preprocessing()` from other scripts (train_model.py).
"""

import pandas as pd
from utils import (
    load_dataset,
    encode_categoricals,
    cap_outliers_iqr,
    NUMERICAL_COLS,
    TARGET_COL,
)

RAW_PATH = "data/student_performance.csv"
CLEAN_PATH = "data/student_performance_clean.csv"


def run_preprocessing(path: str = RAW_PATH, save: bool = True) -> pd.DataFrame:
    df = load_dataset(path)
    print(f"Loaded raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # ---- 1. Remove duplicate records ----
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # ---- 2. Handle missing values ----
    missing_before = df.isnull().sum().sum()
    for col in NUMERICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    for col in ["Internet_Access", "Extra_Classes", "Family_Support"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    print(f"Filled {missing_before} missing values (numeric -> median, categorical -> mode)")

    # ---- 3. Convert categorical data to numeric ----
    df = encode_categoricals(df)

    # ---- 4. Check / cap outliers using IQR ----
    df = cap_outliers_iqr(df, NUMERICAL_COLS)

    # ---- 5. Final sanity check ----
    df = df.dropna(subset=[TARGET_COL])

    if save:
        df.to_csv(CLEAN_PATH, index=False)
        print(f"Saved cleaned dataset to {CLEAN_PATH} -> {df.shape[0]} rows, {df.shape[1]} columns")

    return df


if __name__ == "__main__":
    cleaned = run_preprocessing()
    print(cleaned.head())
    print(cleaned.describe())
