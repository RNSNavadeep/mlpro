import streamlit as st
import pandas as pd
import joblib

# Load model and encoder

model = joblib.load("perfomance.joblib")
encoder = joblib.load("encoder.joblib")

st.set_page_config(page_title="Student Performance Predictor")

st.title("🎓 Student Performance Predictor")

gender = st.selectbox(
"Gender",
["female", "male"]
)

race = st.selectbox(
"Race/Ethnicity",
["group A", "group B", "group C", "group D", "group E"]
)

parent_edu = st.selectbox(
"Parental Level of Education",
[
"some high school",
"high school",
"some college",
"associate's degree",
"bachelor's degree",
"master's degree"
]
)

lunch = st.selectbox(
"Lunch",
["standard", "free/reduced"]
)

test_prep = st.selectbox(
"Test Preparation Course",
["none", "completed"]
)

math_score = st.number_input("Math Score", min_value=0, max_value=100, value=50)

reading_score = st.number_input("Reading Score", min_value=0, max_value=100, value=50)

writing_score = st.number_input("Writing Score", min_value=0, max_value=100, value=50)

avg = (math_score + reading_score + writing_score) / 3

if st.button("Predict"):

    dat = pd.DataFrame({
        "gender": [gender],
        "race/ethnicity": [race],
        "parental level of education": [parent_edu],
        "lunch": [lunch],
        "test preparation course": [test_prep],
        "math score": [math_score],
        "reading score": [reading_score],
        "writing score": [writing_score],
        "avg": [avg]
    })

    cat_cols = [
        "gender",
        "race/ethnicity",
        "parental level of education",
        "lunch",
        "test preparation course"
    ]

    dat[cat_cols] = encoder.transform(dat[cat_cols])

    prediction = model.predict(dat)

    if prediction[0] == 1:
        st.success("✅ PASS")
    else:
        st.error("❌ FAIL")


