"""
predict.py
----------
Phase 7 (Prediction).

Loads the trained model from models/student_model.pkl and predicts a
student's Final_Marks from user-supplied feature values.

Run interactively:
    python src/predict.py

Or import `predict_score()` from other code (e.g. app.py).
"""

import joblib
import pandas as pd

from utils import BINARY_MAP, FAMILY_SUPPORT_MAP

MODEL_PATH = "models/student_model.pkl"


def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def predict_score(
    study_hours: float,
    attendance: float,
    previous_score: float,
    sleep_hours: float,
    assignments_completed: float = 75.0,
    internet_access: str = "Yes",
    extra_classes: str = "No",
    family_support: str = "Medium",
    bundle=None,
) -> float:
    """Predict a student's Final_Marks given raw feature values."""
    if bundle is None:
        bundle = load_model()

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    row = {
        "Study_Hours": study_hours,
        "Attendance": attendance,
        "Previous_Score": previous_score,
        "Sleep_Hours": sleep_hours,
        "Assignments_Completed": assignments_completed,
        "Internet_Access": BINARY_MAP.get(internet_access, 1),
        "Extra_Classes": BINARY_MAP.get(extra_classes, 0),
        "Family_Support": FAMILY_SUPPORT_MAP.get(family_support, 1),
    }

    X = pd.DataFrame([row])[feature_columns]
    prediction = model.predict(X)[0]
    return float(max(0, min(100, prediction)))


def _prompt_float(label, default):
    raw = input(f"{label} [{default}]: ").strip()
    return float(raw) if raw else default


def _prompt_choice(label, choices, default):
    raw = input(f"{label} {choices} [{default}]: ").strip()
    return raw if raw in choices else default


def main():
    bundle = load_model()
    print(f"Loaded model: {bundle['model_name']}")
    print("Enter student details to predict their final score:\n")

    study_hours = _prompt_float("Study Hours/day", 5.0)
    attendance = _prompt_float("Attendance %", 80.0)
    previous_score = _prompt_float("Previous Exam Score", 65.0)
    sleep_hours = _prompt_float("Sleep Hours/night", 7.0)
    assignments_completed = _prompt_float("Assignments Completed %", 75.0)
    internet_access = _prompt_choice("Internet Access", ["Yes", "No"], "Yes")
    extra_classes = _prompt_choice("Extra Classes", ["Yes", "No"], "No")
    family_support = _prompt_choice("Family Support", ["Low", "Medium", "High"], "Medium")

    score = predict_score(
        study_hours,
        attendance,
        previous_score,
        sleep_hours,
        assignments_completed,
        internet_access,
        extra_classes,
        family_support,
        bundle=bundle,
    )

    print(f"\nPredicted Final Marks: {score:.1f} / 100")


if __name__ == "__main__":
    main()
