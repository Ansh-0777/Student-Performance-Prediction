"""
eda.py
------
Phase 3 (Exploratory Data Analysis).

Generates and saves the core EDA plots to images/:
  - distribution_of_marks.png
  - attendance_vs_marks.png
  - study_hours_vs_marks.png
  - correlation_heatmap.png (also regenerated in train_model.py)

Run:
    python src/eda.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocess import run_preprocessing
from utils import TARGET_COL

df = run_preprocessing(save=False)

# ---- Distribution of marks ----
plt.figure(figsize=(7, 5))
plt.hist(df[TARGET_COL], bins=25, color="#4C72B0", edgecolor="white")
plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")
plt.tight_layout()
plt.savefig("images/distribution_of_marks.png", dpi=150)
plt.close()

# ---- Attendance vs Marks ----
plt.figure(figsize=(7, 5))
plt.scatter(df["Attendance"], df[TARGET_COL], alpha=0.4, color="#DD8452")
plt.title("Attendance vs Final Marks")
plt.xlabel("Attendance (%)")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.savefig("images/attendance_vs_marks.png", dpi=150)
plt.close()

# ---- Study Hours vs Marks ----
plt.figure(figsize=(7, 5))
plt.scatter(df["Study_Hours"], df[TARGET_COL], alpha=0.4, color="#55A868")
plt.title("Study Hours vs Final Marks")
plt.xlabel("Study Hours per Day")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.savefig("images/study_hours_vs_marks.png", dpi=150)
plt.close()

print("Saved: images/distribution_of_marks.png")
print("Saved: images/attendance_vs_marks.png")
print("Saved: images/study_hours_vs_marks.png")
