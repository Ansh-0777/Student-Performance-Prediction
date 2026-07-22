"""
utils.py
--------
Shared helper functions used across preprocess.py, train_model.py, and predict.py.
"""

import pandas as pd

TARGET_COL = "Final_Marks"

CATEGORICAL_COLS = ["Internet_Access", "Extra_Classes", "Family_Support"]
NUMERICAL_COLS = [
    "Study_Hours",
    "Attendance",
    "Previous_Score",
    "Sleep_Hours",
    "Assignments_Completed",
]

# Mapping used to convert categorical columns into numeric values
BINARY_MAP = {"Yes": 1, "No": 0}
FAMILY_SUPPORT_MAP = {"Low": 0, "Medium": 1, "High": 2}


def load_dataset(path: str) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    return pd.read_csv(path)


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Yes/No and ordinal categorical columns into numeric values."""
    df = df.copy()
    if "Internet_Access" in df.columns:
        df["Internet_Access"] = df["Internet_Access"].map(BINARY_MAP)
    if "Extra_Classes" in df.columns:
        df["Extra_Classes"] = df["Extra_Classes"].map(BINARY_MAP)
    if "Family_Support" in df.columns:
        df["Family_Support"] = df["Family_Support"].map(FAMILY_SUPPORT_MAP)
    return df


def cap_outliers_iqr(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Cap outliers in the given numeric columns using the IQR rule."""
    df = df.copy()
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def get_feature_columns():
    """Return the ordered list of feature columns the model expects."""
    return NUMERICAL_COLS + CATEGORICAL_COLS
