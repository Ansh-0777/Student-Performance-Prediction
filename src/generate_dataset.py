"""
generate_dataset.py
--------------------
Generates a realistic, synthetic student-performance dataset and saves it to
data/student_performance.csv

NOTE: In a real project you would download an actual dataset from Kaggle,
e.g. "Student Performance Data Set" or "Students Performance in Exams".
Since this environment has no internet access to Kaggle, this script builds
a synthetic dataset with realistic statistical relationships between
features and the target (Final_Marks), so the rest of the pipeline
(cleaning, EDA, modeling) behaves the way it would on real data.

To use a real Kaggle dataset instead: download the CSV, place it at
data/student_performance.csv with matching column names, and skip this
script.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1000

# ----- Base features -----
study_hours = np.round(np.clip(np.random.normal(4.5, 2.0, N), 0, 12), 1)
attendance = np.round(np.clip(np.random.normal(80, 12, N), 40, 100), 1)
previous_score = np.round(np.clip(np.random.normal(65, 15, N), 20, 100), 1)
sleep_hours = np.round(np.clip(np.random.normal(6.8, 1.3, N), 3, 10), 1)
internet_access = np.random.choice(["Yes", "No"], size=N, p=[0.78, 0.22])
extra_classes = np.random.choice(["Yes", "No"], size=N, p=[0.4, 0.6])
assignments_completed = np.round(np.clip(np.random.normal(75, 18, N), 0, 100), 1)
family_support = np.random.choice(["Low", "Medium", "High"], size=N, p=[0.25, 0.45, 0.3])

# ----- Introduce some missing values (realistic messiness) -----
for col_arr, frac in [(sleep_hours, 0.03), (attendance, 0.02), (assignments_completed, 0.02)]:
    idx = np.random.choice(N, size=int(N * frac), replace=False)
    col_arr[idx] = np.nan

internet_access = internet_access.astype(object)
idx = np.random.choice(N, size=int(N * 0.02), replace=False)
internet_access[idx] = None

# ----- Build target: Final_Marks as a function of features + noise -----
family_support_map = {"Low": -3, "Medium": 0, "High": 3}
family_support_effect = np.array([family_support_map[f] for f in family_support])
internet_effect = np.where(internet_access == "Yes", 2.5, -2.5)
extra_class_effect = np.where(extra_classes == "Yes", 3.0, 0.0)

final_marks = (
    0.35 * (np.nan_to_num(sleep_hours, nan=6.8) * 0)  # placeholder, replaced below
)

final_marks = (
    2.8 * study_hours
    + 0.28 * np.nan_to_num(attendance, nan=80)
    + 0.32 * previous_score
    + 1.4 * np.nan_to_num(sleep_hours, nan=6.8)
    + 0.15 * np.nan_to_num(assignments_completed, nan=75)
    + internet_effect
    + extra_class_effect
    + family_support_effect
    + np.random.normal(0, 6, N)
)

# Sleep has diminishing/negative returns past ~9 hours (oversleeping)
sleep_filled = np.nan_to_num(sleep_hours, nan=6.8)
final_marks -= np.clip(sleep_filled - 9, 0, None) * 4

final_marks = np.round(np.clip(final_marks, 0, 100), 1)

df = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Previous_Score": previous_score,
    "Sleep_Hours": sleep_hours,
    "Internet_Access": internet_access,
    "Extra_Classes": extra_classes,
    "Assignments_Completed": assignments_completed,
    "Family_Support": family_support,
    "Final_Marks": final_marks,
})

# ----- Inject a handful of duplicate rows (realistic messiness) -----
dupes = df.sample(15, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# ----- Inject a few outliers -----
outlier_idx = np.random.choice(df.index, size=5, replace=False)
df.loc[outlier_idx, "Study_Hours"] = np.random.uniform(18, 25, size=5)

df.to_csv("data/student_performance.csv", index=False)
print(f"Saved dataset with {len(df)} rows to data/student_performance.csv")
print(df.head())
