import streamlit as st
import pandas as pd
import pickle
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE SETTING ----------------
st.set_page_config(
    page_title="Exam Score Prediction",
    page_icon="📚",
    layout="centered"
)

# ---------------- TITLE ----------------
st.title("📚 Exam Score Prediction App")
st.write("Enter student details to predict exam score.")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    try:
        with open('tuned_xgboost_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except FileNotFoundError:
        st.error("Model file not found.")
        return None

@st.cache_resource
def load_label_encoder():
    try:
        with open('label_encoder.pkl', 'rb') as f:
            le_age_category = pickle.load(f)
        return le_age_category
    except FileNotFoundError:
        st.error("Label encoder file not found.")
        return None

model = load_model()
le_age_category = load_label_encoder()

if model is None or le_age_category is None:
    st.stop()

# ---------------- CATEGORY MAPS ----------------
sleep_quality_map = {
    'average': 0,
    'good': 1,
    'poor': 2
}

study_method_map = {
    'coaching': 0,
    'group study': 1,
    'online videos': 2,
    'self-study': 3
}

facility_rating_map = {
    'high': 0,
    'low': 1,
    'medium': 2
}

# ---------------- FORM ----------------
st.header("Student Information")

with st.form("prediction_form"):

    # ONE BY ONE INPUTS
    age = st.slider(
        "Age",
        15,
        50,
        20
    )

    study_hours = st.number_input(
        "Study Hours per Week",
        min_value=0.0,
        max_value=20.0,
        value=5.0,
        step=0.1
    )

    class_attendance = st.number_input(
        "Class Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=75.0,
        step=0.1
    )

    sleep_hours = st.number_input(
        "Sleep Hours per Night",
        min_value=0.0,
        max_value=12.0,
        value=7.0,
        step=0.1
    )

    sleep_quality = st.selectbox(
        "Sleep Quality",
        options=list(sleep_quality_map.keys())
    )

    study_method = st.selectbox(
        "Study Method",
        options=list(study_method_map.keys())
    )

    facility_rating = st.selectbox(
        "Facility Rating",
        options=list(facility_rating_map.keys())
    )

    # BUTTON
    submitted = st.form_submit_button("Predict Exam Score")

    # ---------------- PREDICTION ----------------
    if submitted:

        age_bins = [15, 18, 25, 35, 50]
        age_labels = ['<18', '18-24', '25-34', '35+']

        age_category_str = pd.cut(
            [age],
            bins=age_bins,
            labels=age_labels,
            right=False
        )[0]

        age_category_encoded = le_age_category.transform(
            [age_category_str]
        )[0]

        sleep_quality_encoded = sleep_quality_map[sleep_quality]
        study_method_encoded = study_method_map[study_method]
        facility_rating_encoded = facility_rating_map[facility_rating]

        input_data = pd.DataFrame(
            [[
                age,
                study_hours,
                class_attendance,
                sleep_hours,
                sleep_quality_encoded,
                study_method_encoded,
                facility_rating_encoded,
                age_category_encoded
            ]],
            columns=[
                'age',
                'study_hours',
                'class_attendance',
                'sleep_hours',
                'sleep_quality',
                'study_method',
                'facility_rating',
                'age_category'
            ]
        )

        prediction = model.predict(input_data)[0]

        # RESULT
        st.subheader("🎯 Predicted Exam Score")
        st.success(f"{prediction:.2f}")

# ---------------- FOOTER ----------------
st.caption(
    "Prediction based on trained XGBoost model."
)