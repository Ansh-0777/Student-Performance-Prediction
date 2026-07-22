"""
app.py
------
Streamlit web app for the Student Performance Prediction project (Phase 8).

Run:
    streamlit run app.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
from predict import load_model, predict_score

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")

st.title("🎓 Student Performance Prediction")
st.write(
    "Enter a student's details below and click **Predict** to estimate their "
    "final exam score."
)

try:
    bundle = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False
    st.error(
        "No trained model found at `models/student_model.pkl`. "
        "Run `python src/train_model.py` first."
    )

if model_loaded:
    st.caption(f"Using model: **{bundle['model_name']}**  |  Test R²: {bundle['metrics']['R2']:.3f}")

    col1, col2 = st.columns(2)

    with col1:
        study_hours = st.slider("Study Hours per day", 0.0, 12.0, 5.0, 0.5)
        attendance = st.slider("Attendance (%)", 40.0, 100.0, 80.0, 1.0)
        previous_score = st.slider("Previous Exam Score", 0.0, 100.0, 65.0, 1.0)
        sleep_hours = st.slider("Sleep Hours per night", 3.0, 10.0, 7.0, 0.5)

    with col2:
        assignments_completed = st.slider("Assignments Completed (%)", 0.0, 100.0, 75.0, 1.0)
        internet_access = st.radio("Internet Access", ["Yes", "No"], horizontal=True)
        extra_classes = st.radio("Extra Classes", ["Yes", "No"], horizontal=True)
        family_support = st.selectbox("Family Support", ["Low", "Medium", "High"], index=1)

    st.divider()

    if st.button("Predict", type="primary", use_container_width=True):
        score = predict_score(
            study_hours=study_hours,
            attendance=attendance,
            previous_score=previous_score,
            sleep_hours=sleep_hours,
            assignments_completed=assignments_completed,
            internet_access=internet_access,
            extra_classes=extra_classes,
            family_support=family_support,
            bundle=bundle,
        )

        st.metric("Predicted Final Marks", f"{score:.1f} / 100")

        if score >= 85:
            st.success("Excellent predicted performance! 🌟")
        elif score >= 70:
            st.info("Good predicted performance. 👍")
        elif score >= 50:
            st.warning("Average predicted performance — more study time or attendance could help.")
        else:
            st.error("At-risk predicted performance — consider extra support and study hours.")
