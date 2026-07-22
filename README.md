# Student Performance Prediction Using Machine Learning

Predict a student's final academic score from study habits, attendance, prior
performance, sleep, and other lifestyle factors using regression models.

## Objective

Develop a machine learning model that predicts a student's academic
performance based on study hours, attendance, previous grades, sleep habits,
internet access, extra classes, assignment completion, and family support.

## Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Scikit-learn, Joblib
- **Environments:** Jupyter Notebook, VS Code
- **Web App:** Streamlit

## Dataset

`data/student_performance.csv` contains 1,000+ synthetic student records with
the following columns:

| Column | Description |
|---|---|
| `Study_Hours` | Average hours studied per day |
| `Attendance` | Attendance percentage |
| `Previous_Score` | Score on the previous exam |
| `Sleep_Hours` | Average hours slept per night |
| `Internet_Access` | Whether the student has internet access (Yes/No) |
| `Extra_Classes` | Whether the student takes extra tuition (Yes/No) |
| `Assignments_Completed` | Percentage of assignments completed |
| `Family_Support` | Level of family support (Low/Medium/High) |
| `Final_Marks` | **Target** — final exam score (0–100) |

> **Note:** This environment has no internet access to Kaggle, so
> `src/generate_dataset.py` builds a synthetic dataset with realistic,
> deliberately-encoded relationships between features and the target,
> plus injected messiness (duplicates, missing values, outliers) so the
> cleaning/EDA/modeling pipeline behaves the way it would on real data.
> **To use a real Kaggle dataset**, download one such as ["Student
> Performance Data Set"](https://www.kaggle.com/) or "Students Performance
> in Exams," rename columns to match the table above, and drop the file at
> `data/student_performance.csv` - the rest of the pipeline works unchanged.

## Project Structure

```
Student-Performance-Prediction/
│
├── data/
│   └── student_performance.csv
│
├── notebooks/
│   ├── data_analysis.ipynb       # Phases 1–3
│   └── model_training.ipynb      # Phases 4–7
│
├── src/
│   ├── generate_dataset.py       # builds the synthetic dataset
│   ├── preprocess.py             # Phase 2 + Phase 4
│   ├── eda.py                    # Phase 3 (saves plots to images/)
│   ├── train_model.py            # Phase 5 + Phase 6
│   ├── predict.py                # Phase 7 (CLI prediction)
│   └── utils.py                  # shared helpers/constants
│
├── models/
│   └── student_model.pkl
│
├── images/
│   ├── distribution_of_marks.png
│   ├── attendance_vs_marks.png
│   ├── study_hours_vs_marks.png
│   ├── correlation_heatmap.png
│   └── feature_importance.png
│
├── app.py                        # Phase 8 (Streamlit web app)
├── requirements.txt
├── README.md
├── report.pdf
└── LICENSE
```

## Machine Learning Pipeline

**Phase 1 - Data Collection:** load the dataset, preview records, inspect schema.

**Phase 2 - Data Cleaning:** drop duplicates, impute missing values
(median for numeric, mode for categorical), cap outliers with the IQR rule.

**Phase 3 - EDA:** distribution of marks, attendance vs. marks, study hours
vs. marks, and a correlation heatmap (see `images/`).

**Phase 4 - Feature Engineering:** encode `Internet_Access`/`Extra_Classes`
as binary, `Family_Support` as an ordinal scale, and select the final
feature set.

**Phase 5 - Model Building:** train and compare three regressors —
Linear Regression, Decision Tree Regressor, and Random Forest Regressor.

**Phase 6 - Model Evaluation:** compare MAE, MSE, RMSE, and R² on a held-out
test set (20%).

**Phase 7 - Prediction:** `src/predict.py` loads the saved model and predicts
a score from user-entered values (CLI).

**Phase 8 - Web App:** `app.py` provides an interactive Streamlit UI for the
same prediction flow.

## Results (on the synthetic dataset)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Linear Regression (selected)** | **4.91** | **6.29** | **0.63** |
| Random Forest Regressor | 5.87 | 7.38 | 0.48 |
| Decision Tree Regressor | 7.30 | 9.21 | 0.20 |

**Why Linear Regression was selected:** the target in this dataset was
generated as a largely additive, linear combination of the features, so
Linear Regression achieved the highest R² and lowest error on the test set —
it generalizes better than the tree-based models, which tend to overfit on a
dataset of this size when relationships are mostly linear. On a real Kaggle
dataset, re-run `train_model.py`; if relationships are more non-linear, the
Random Forest Regressor may outperform Linear Regression instead - the script
automatically selects whichever model scores highest on R².

## How to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Regenerate the dataset**
   ```bash
   python src/generate_dataset.py
   ```

3. **Run the full pipeline** (cleaning → EDA plots → train → save model),
   all from the project root:
   ```bash
   python src/eda.py
   python src/train_model.py
   ```

4. **Make a prediction from the command line**
   ```bash
   python src/predict.py
   ```

5. **Launch the web app**
   ```bash
   streamlit run app.py
   ```

6. **Explore the notebooks**
   ```bash
   jupyter notebook notebooks/
   ```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
