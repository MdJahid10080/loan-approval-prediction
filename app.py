import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "loan_approval_dataset.xls"
MODEL_PATH = BASE_DIR / "loan_approval_model.pkl"
TARGET = "loan_status"
ID_COLUMNS = ["loan_id", "Loan_ID", "id", "ID"]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_reference_data():
    # The uploaded .xls file contains comma-separated text, so read it as CSV.
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    for column in data.select_dtypes(include=["object", "str"]).columns:
        data[column] = data[column].str.strip()
    data = data.drop_duplicates()
    return data

st.title("🏦 Loan Approval Prediction")
st.write("Enter applicant details to estimate whether the application is likely to be approved or rejected.")
st.caption("Educational machine-learning demonstration. This prediction is not a lending decision or financial advice.")

try:
    data = load_reference_data()
    model = load_model()
except Exception as error:
    st.error("The model or dataset could not be loaded. Check that the files are in the repository root.")
    st.exception(error)
    st.stop()

if TARGET not in data.columns:
    st.error(f"Dataset must contain a '{TARGET}' column.")
    st.stop()

feature_data = data.drop(columns=[TARGET] + [c for c in ID_COLUMNS if c in data.columns])
feature_data = feature_data.copy()

# Recreate the same one-hot encoded feature order used when training the model.
encoded_reference = pd.get_dummies(feature_data, drop_first=True, dtype=int)
model_features = list(encoded_reference.columns)

if len(model_features) != getattr(model, "n_features_in_", len(model_features)):
    st.error(
        "The saved model and dataset do not match. Please upload the dataset used to train "
        "loan_approval_model.pkl, or retrain and save the model from the current notebook."
    )
    st.stop()

st.subheader("Applicant information")
with st.form("loan_application_form"):
    values = {}
    left, right = st.columns(2)
    for index, column in enumerate(feature_data.columns):
        target_col = left if index % 2 == 0 else right
        series = feature_data[column]
        with target_col:
            if pd.api.types.is_numeric_dtype(series):
                minimum = float(series.min())
                maximum = float(series.max())
                default = float(series.median())
                step = 1.0 if pd.api.types.is_integer_dtype(series) else max((maximum - minimum) / 100, 0.01)
                values[column] = st.number_input(
                    column.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=min(max(default, minimum), maximum),
                    step=step,
                )
            else:
                options = sorted(series.dropna().astype(str).unique().tolist())
                values[column] = st.selectbox(column.replace("_", " ").title(), options)

    submitted = st.form_submit_button("Predict loan status", type="primary", use_container_width=True)

if submitted:
    applicant = pd.DataFrame([values], columns=feature_data.columns)
    for column in feature_data.columns:
        if pd.api.types.is_numeric_dtype(feature_data[column]):
            applicant[column] = pd.to_numeric(applicant[column])
    encoded_applicant = pd.get_dummies(applicant, drop_first=True, dtype=int)
    encoded_applicant = encoded_applicant.reindex(columns=model_features, fill_value=0)

    try:
        prediction = model.predict(encoded_applicant)[0]
        st.divider()
        st.subheader("Prediction result")
        if str(prediction).strip().lower() == "approved":
            st.success(f"Predicted status: {prediction}")
        else:
            st.warning(f"Predicted status: {prediction}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(encoded_applicant)[0]
            probability_table = pd.DataFrame({
                "Loan status": model.classes_,
                "Model probability": probabilities,
            }).sort_values("Model probability", ascending=False)
            st.write("Model probability estimates")
            st.dataframe(
                probability_table.style.format({"Model probability": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )
        st.caption("Probabilities are model estimates, not guarantees. Do not use this demo as the sole basis for a real credit decision.")
    except Exception as error:
        st.error("Prediction failed. Confirm that the model was trained with the same feature columns and encoding.")
        st.exception(error)

with st.expander("About this project"):
    st.write(
        "This project uses a Random Forest Classifier trained on the loan approval dataset. "
        "Categorical inputs are one-hot encoded and aligned to the feature columns reconstructed "
        "from the training dataset."
    )
