import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Load model
model = joblib.load("fraud_model_xgb.pkl")

# Updated features (13 features, precision-focused model)
features = [
    "V14", "V17", "V10", "V12", "V4", "V11",
    "V16", "V18", "V3", "V7", "V21", "V27", "Amount"
]

st.title("💳 Credit Card Fraud Detection Dashboard (XGBoost, 13 features)")

# --- Section 1: Manual input ---
st.header("🔹 Test a Single Transaction")

# Dynamically build inputs
inputs = []
for f in features:
    default_val = 0.0 if f != "Amount" else 100.0
    min_val = -10.0 if f != "Amount" else 0.0
    max_val = 10.0 if f != "Amount" else 5000.0
    val = st.number_input(f"{f}", min_val, max_val, default_val)
    inputs.append(val)

# Threshold slider
threshold = st.slider("⚖️ Set Fraud Probability Threshold", 0.1, 0.99, 0.5, 0.01)

if st.button("Predict Fraud for Single Transaction"):
    input_data = pd.DataFrame([inputs], columns=features)
    probability = model.predict_proba(input_data)[0, 1]
    prediction = 1 if probability >= threshold else 0

    st.write("### Prediction:", "🚨 Fraud" if prediction == 1 else "✅ Legit")
    st.write("Fraud Probability:", round(probability, 3))

# --- Section 2: CSV Upload ---
st.header("📂 Batch Prediction from CSV")

uploaded_file = st.file_uploader("Upload a CSV file with transactions", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)

    if all(f in data.columns for f in features):
        st.write("Preview of uploaded data:")
        st.dataframe(data.head())

        if st.button("Run Batch Predictions"):
            probabilities = model.predict_proba(data[features])[:, 1]
            predictions = (probabilities >= threshold).astype(int)

            data["Fraud_Probability"] = probabilities
            data["Fraud_Prediction"] = predictions

            st.subheader("Predictions on Uploaded Data")
            st.dataframe(data.head(20))

            fraud_count = sum(predictions)
            legit_count = len(predictions) - fraud_count

            st.write(f"✅ Legit: {legit_count}, 🚨 Fraud: {fraud_count}")

            # Bar chart
            fig, ax = plt.subplots()
            ax.bar(["Legit", "Fraud"], [legit_count, fraud_count], color=["green", "red"])
            ax.set_title("Fraud vs Legit Count in Uploaded Data")
            st.pyplot(fig)
    else:
        st.error(f"Uploaded file must contain columns: {features}")

# --- Section 3: Download Sample CSV ---
st.header("📥 Download Sample CSV Template")

# Try to load real fraud/legit examples if you have training data saved
try:
    df = pd.read_csv("creditcard.csv")  # original dataset
    fraud_example = df[df["Class"] == 1].iloc[0][features].values
    legit_example = df[df["Class"] == 0].iloc[0][features].values
    borderline_example = legit_example + np.random.normal(0, 0.5, len(features))
    
    sample_data = pd.DataFrame([fraud_example, legit_example, borderline_example], columns=features)
    sample_data["True_Label"] = [1, 0, 0]  # fraud, legit, borderline

except Exception as e:
    st.warning("Could not load original dataset, using synthetic examples instead.")
    sample_data = pd.DataFrame([
        [-5.2, 7.8, -6.1, 5.4, -4.7, -2.9, 6.5, -7.2, 4.8, -6.9, 7.1, -5.4, 1200.50],
        [0.1, -0.2, 0.3, -0.1, 0.0, 0.2, -0.3, 0.1, -0.4, 0.2, -0.1, 0.1, 25.50],
        [-1.3, 1.5, -0.8, 1.2, -0.9, 0.4, 0.8, -0.6, 1.1, -0.7, 0.9, -0.3, 350.00]
    ], columns=features)
    sample_data["True_Label"] = [1, 0, 0]

# Provide download button
csv = sample_data.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download Sample CSV", csv, "sample_transactions.csv", "text/csv")