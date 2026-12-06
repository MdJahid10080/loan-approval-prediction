# Loan Approval Prediction

A beginner-friendly machine-learning project that estimates whether a loan application is likely to be **Approved** or **Rejected** using a Random Forest Classifier.

## Live application

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=MdJahid10080/loan-approval-prediction&branch=main&mainModule=app.py)

**Deploy the app:** [Open this repository in Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=MdJahid10080/loan-approval-prediction&branch=main&mainModule=app.py)

After completing deployment, Streamlit will provide a public app URL. Add that URL above as the live application link.

## Project files

- `loan_approval.ipynb` — exploratory data analysis, preprocessing, model training and evaluation.
- `loan_approval_dataset.xls` — dataset used by the notebook and web app. Although the filename ends in `.xls`, the uploaded file contains comma-separated text and is read with `pandas.read_csv()`.
- `loan_approval_model.pkl` — saved Random Forest model.
- `app.py` — Streamlit web application.
- `requirements.txt` — Python dependencies.

## Run locally

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

The dataset and model files must remain in the repository root next to `app.py`.

## Deploy on Streamlit Community Cloud

1. Click the **Deploy the app** link above.
2. Sign in using the GitHub account that owns this repository.
3. Confirm repository `MdJahid10080/loan-approval-prediction`, branch `main`, and main file path `app.py`.
4. Select **Deploy**.

Streamlit Community Cloud will install the packages from `requirements.txt`.

## Model workflow

The notebook uses one algorithm: `RandomForestClassifier`. It removes duplicate rows and the loan ID field, fills missing values, applies one-hot encoding to categorical columns, trains and evaluates the model, and saves the model with Joblib.

The app recreates the one-hot encoded feature columns from the committed dataset and aligns applicant inputs to that feature order before prediction. It checks the model's expected feature count to help catch a mismatched model or dataset.

## Important note

This is an educational demonstration, not a production credit-scoring system. Predictions and probabilities are estimates and must not be treated as a guarantee or used as the sole basis for lending decisions. Real lending systems require validation, fairness testing, security, privacy controls, regulatory review, and human oversight.
