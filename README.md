# Loan Approval Prediction

A beginner-friendly machine-learning project that estimates whether a loan application is likely to be **Approved** or **Rejected** using a Random Forest Classifier.

## Live application

[![Open Live App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mdjahid10080-loan-approval-prediction-app-vqlsza.streamlit.app/)

**Try the application:** [Loan Approval Prediction — Live Demo](https://mdjahid10080-loan-approval-prediction-app-vqlsza.streamlit.app/)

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

The application is already deployed. To manage or redeploy it, open [Streamlit Community Cloud](https://share.streamlit.io/), sign in with the GitHub account that owns this repository, and select this app.

## Model workflow

The notebook uses one algorithm: `RandomForestClassifier`. It removes duplicate rows and the loan ID field, fills missing values, applies one-hot encoding to categorical columns, trains and evaluates the model, and saves the model with Joblib.

The app recreates the one-hot encoded feature columns from the committed dataset and aligns applicant inputs to that feature order before prediction. It checks the model's expected feature count to help catch a mismatched model or dataset.

## Important note

This is an educational demonstration, not a production credit-scoring system. Predictions and probabilities are estimates and must not be treated as a guarantee or used as the sole basis for lending decisions. Real lending systems require validation, fairness testing, security, privacy controls, regulatory review, and human oversight.
