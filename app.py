import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "loan_approval_dataset.xls"
MODEL_PATH = BASE_DIR / "loan_approval_model.pkl"
TARGET = "loan_status"
ID_COLUMNS = ["loan_id", "Loan_ID", "id", "ID"]

st.title("🏦 Loan Approval Prediction")
st.write("Enter applicant details to estimate whether a loan application is likely to be approved or rejected.")
st.caption("Educational demonstration only. This is not a lending decision, financial advice, or a guarantee.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_reference_data():
    # The repository file contains CSV text despite its .xls extension.
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    for column in data.select_dtypes(include=["object", "str"]).columns:
        data[column] = data[column].str.strip()
    return data.drop_duplicates()

try:
    data = load_reference_data()
    model = load_model()
except Exception:
    st.error("The model or dataset could not be loaded. Check that both files are in the repository root and that the saved model is compatible with the installed scikit-learn version.")
    st.stop()

if TARGET not in data.columns:
    st.error("The dataset is missing the loan_status target column.")
    st.stop()

feature_data = data.drop(columns=[TARGET] + [c for c in ID_COLUMNS if c in data.columns]).copy()
encoded_reference = pd.get_dummies(feature_data, drop_first=True, dtype=int)
model_features = list(encoded_reference.columns)
expected_count = getattr(model, "n_features_in_", len(model_features))
saved_feature_names = getattr(model, "feature_names_in_", None)

if len(model_features) != expected_count:
    st.error("The saved model and dataset have different feature counts. Use the exact dataset used to train the model.")
    st.stop()

if saved_feature_names is not None and list(saved_feature_names) != model_features:
    st.error("The model feature names or order do not match the current dataset. Retrain and save the model using the notebook in this repository.")
    st.stop()

st.sidebar.header("Model information")
st.sidebar.write("**Algorithm:** Random Forest Classifier")
st.sidebar.write(f"**Dataset rows:** {len(data):,}")
st.sidebar.write(f"**Input features:** {len(model_features)}")
st.sidebar.info("The model considers applicant details together. It does not use a fixed rule that applicants with no assets must be rejected.")

st.subheader("Applicant information")
st.write("Enter the applicant's details. Monetary values use the same currency units as the dataset.")

with st.form("loan_application_form"):
    values = {}
    left, right = st.columns(2)
    for index, column in enumerate(feature_data.columns):
        target_col = left if index % 2 == 0 else right
        series = feature_data[column]
        label = column.replace("_", " ").title()
        with target_col:
            if pd.api.types.is_numeric_dtype(series):
                default = float(series.median())
                integer = pd.api.types.is_integer_dtype(series)
                args = {
                    "label": label,
                    "value": default,
                    "step": 1.0 if integer else max(abs(default) / 100, 0.01),
                    "format": "%.0f" if integer else "%.2f",
                }
                if column == "cibil_score":
                    args["min_value"] = 300.0
                    args["max_value"] = 900.0
                    args["help"] = "Enter a CIBIL score from 300 to 900."
                elif column == "loan_term":
                    args["min_value"] = 1.0
                    args["help"] = "Loan term must be greater than zero."
                elif column == "no_of_dependents" or "asset" in column or "income" in column or "loan_amount" in column:
                    args["min_value"] = 0.0
                    args["help"] = "This value cannot be negative."
                values[column] = st.number_input(**args)
            else:
                options = sorted(series.dropna().astype(str).unique().tolist())
                if not options:
                    st.error(f"No choices are available for {label}.")
                    st.stop()
                values[column] = st.selectbox(label, options)

    submitted = st.form_submit_button("Predict loan status", type="primary", use_container_width=True)

if submitted:
    applicant = pd.DataFrame([values], columns=feature_data.columns)
    errors = []
    for column in feature_data.columns:
        if pd.api.types.is_numeric_dtype(feature_data[column]):
            value = float(applicant.at[0, column])
            if column == "cibil_score" and not 300 <= value <= 900:
                errors.append("CIBIL score must be between 300 and 900.")
            elif column == "loan_term" and value <= 0:
                errors.append("Loan term must be greater than zero.")
            elif (column == "no_of_dependents" or "asset" in column or "income" in column or "loan_amount" in column) and value < 0:
                errors.append(f"{column.replace('_', ' ').title()} cannot be negative.")

    if errors:
        for message in errors:
            st.error(message)
        st.stop()

    encoded_applicant = pd.get_dummies(applicant, drop_first=True, dtype=int)
    encoded_applicant = encoded_applicant.reindex(columns=model_features, fill_value=0)

    if list(encoded_applicant.columns) != model_features:
        st.error("Applicant features could not be aligned with the trained model.")
        st.stop()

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
                "Estimated probability": probabilities,
            }).sort_values("Estimated probability", ascending=False)
            st.write("**Model probability estimates**")
            st.dataframe(
                probability_table.style.format({"Estimated probability": "{:.1%}"}),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Probability estimates are not available for this model.")

        with st.expander("What factors does the model consider?"):
            st.write("This chart shows global feature importance across the trained Random Forest. It is not a personalized explanation for this applicant and does not show whether a feature increased or decreased this individual prediction.")
            if hasattr(model, "feature_importances_"):
                importance = pd.DataFrame({
                    "Feature": model_features,
                    "Importance": model.feature_importances_,
                }).sort_values("Importance", ascending=False).head(10)
                importance["Feature"] = importance["Feature"].str.replace("_", " ").str.title()
                st.bar_chart(importance.set_index("Feature"))
            else:
                st.info("Feature importance is not available for this saved model.")

        with st.expander("Review applicant information"):
            summary = pd.DataFrame({
                "Applicant detail": [c.replace("_", " ").title() for c in applicant.columns],
                "Entered value": [applicant.iloc[0][c] for c in applicant.columns],
            })
            st.dataframe(summary, use_container_width=True, hide_index=True)

        st.caption("Probabilities are model estimates, not guarantees. Predictions may be less reliable for unusual values outside the training data. Do not use this demo as the sole basis for a real credit decision.")
    except Exception:
        st.error("Prediction failed. Check that the saved model was trained with the same dataset, preprocessing, and feature columns.")

with st.expander("About this project"):
    st.markdown(
        "This project uses one algorithm: Random Forest Classifier. The notebook performs data cleaning, pandas one-hot encoding, training, evaluation, cross-validation, and feature-importance analysis. The app aligns applicant inputs to the saved model's exact feature names and order. This remains an educational project, not a production lending system."
    )
