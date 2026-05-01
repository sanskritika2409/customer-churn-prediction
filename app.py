import streamlit as st
import pandas as pd
import joblib

st.title("📊 Customer Churn Prediction")

model = joblib.load("models/churn_model.pkl")
columns = joblib.load("models/columns.pkl")

# User inputs
tenure = st.slider("Tenure", 0, 72)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0)
gender = st.selectbox("Gender", ["Male", "Female"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

# Create input dictionary
input_dict = {
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "gender_" + gender: 1,
    "Contract_" + contract: 1
}

# Convert to dataframe
input_df = pd.DataFrame([input_dict])

# Add missing columns
for col in columns:
    if col not in input_df:
        input_df[col] = 0

# Ensure correct order
input_df = input_df[columns]

# Predict
if st.button("Predict"):
    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.error("⚠️ Customer likely to churn")
    else:
        st.success("✅ Customer will stay")