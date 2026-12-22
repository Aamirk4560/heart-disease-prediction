import pandas as pd
import streamlit as st

from model import train_model

CHEST_PAIN = {
    "Typical angina": "TA",
    "Atypical angina": "ATA",
    "Non-anginal pain": "NAP",
    "No symptoms": "ASY",
}
RESTING_ECG = {"Normal": "Normal", "ST-T wave abnormality": "ST", "Left ventricular hypertrophy": "LVH"}
ST_SLOPE = {"Upsloping": "Up", "Flat": "Flat", "Downsloping": "Down"}

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")


@st.cache_resource(show_spinner="Training the model...")
def get_model():
    return train_model()


model = get_model()

st.title("❤️ Heart Disease Prediction")
st.write("Estimate heart disease risk from clinical measurements.")
st.info("This is a learning project, not a medical device. Always consult a doctor about your health.")

with st.form("patient"):
    left, middle, right = st.columns(3)
    with left:
        age = st.number_input("Age", 20, 100, 50)
        sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
        chest_pain = st.selectbox("Chest pain type", list(CHEST_PAIN))
        angina = st.radio("Exercise-induced angina", ["No", "Yes"], horizontal=True)
    with middle:
        resting_bp = st.number_input("Resting blood pressure (mm Hg)", 80, 220, 120)
        cholesterol = st.number_input(
            "Cholesterol (mg/dl)", 0, 650, 200, help="Enter 0 if it has not been measured."
        )
        sugar = st.radio("Fasting blood sugar above 120 mg/dl", ["No", "Yes"], horizontal=True)
    with right:
        max_hr = st.number_input("Maximum heart rate", 60, 210, 150)
        oldpeak = st.number_input("ST depression (oldpeak)", -3.0, 7.0, 0.0, step=0.1)
        slope = st.selectbox("ST slope", list(ST_SLOPE))
        ecg = st.selectbox("Resting ECG", list(RESTING_ECG))
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    patient = pd.DataFrame(
        {
            "Age": [age],
            "RestingBP": [resting_bp],
            "Cholesterol": [cholesterol if cholesterol > 0 else float("nan")],
            "FastingBS": [int(sugar == "Yes")],
            "MaxHR": [max_hr],
            "Oldpeak": [oldpeak],
            "Sex": [sex[0]],
            "ChestPainType": [CHEST_PAIN[chest_pain]],
            "RestingECG": [RESTING_ECG[ecg]],
            "ExerciseAngina": [angina[0]],
            "ST_Slope": [ST_SLOPE[slope]],
        }
    )
    risk = model.predict_proba(patient)[0, 1]
    st.metric("Estimated probability of heart disease", f"{risk:.0%}")
    if risk >= 0.5:
        st.error("Higher risk. Please talk to a doctor.")
    else:
        st.success("Lower risk according to this model.")

st.divider()
st.caption("Developed by the Cardiopulse Guardian Team")
