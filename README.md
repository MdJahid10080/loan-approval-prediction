# Loan Approval Prediction

A beginner-friendly machine-learning project that estimates whether a loan application is likely to be **Approved** or **Rejected** using one algorithm: **Random Forest Classifier**.

## Live application

[![Open Live App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://mdjahid10080-loan-approval-prediction-app-vqlsza.streamlit.app/)

**Try the application:** [Loan Approval Prediction — Live Demo](https://mdjahid10080-loan-approval-prediction-app-vqlsza.streamlit.app/)

## Project workflow

1. Load and inspect the loan dataset.
2. Clean column names and text values; remove duplicate records and the loan ID.
3. Handle missing numerical and categorical values.
4. Convert categorical variables with pandas one-hot encoding.
5. Split the data into training and test sets.
6. Train a Random Forest Classifier.
7. Evaluate accuracy, precision, recall, F1-score, and a confusion matrix.
8. Run 5-fold cross-validation using macro F1.
9. Save the trained model with Joblib and use it in a Streamlit application.

## Project workflow diagram

```mermaid
flowchart TD
    A[Loan dataset] --> B[Data cleaning]
    B --> C[Handle missing values]
    C --> D[Pandas one-hot encoding]
    D --> E[Train/test split]
    E --> F[Random Forest Classifier]
    F --> G[Model evaluation]
    G --> H[Save model with Joblib]
    H --> I[Streamlit applicant form]
    I --> J[Prediction and probability estimates]
```

## Project files

- \`loan_approval.ipynb\` — data exploration, preprocessing, model training, evaluation, cross-validation, and feature importance.
- \`loan_approval_dataset.xls\` — dataset used by the notebook and app. Despite the \`.xls\` extension, this file contains comma-separated text and is read with \`pandas.read_csv()\`.
- \`loan_approval_model.pkl\` — saved Random Forest model.
- \`app.py\` — Streamlit web application.
- \`requirements.txt\` — Python dependencies.

## Application features

- Applicant form with validation for negative values, loan term, and CIBIL score.
- No arbitrary maximum limits on income, loan amount, or asset values.
- Predicted loan status and model probability estimates, when supported.
- Global Random Forest feature-importance chart.
- Applicant input summary.
- Checks model feature names and feature order against the dataset before prediction.

**Feature-importance note:** the chart represents global importance across the trained model. It is not a personalized explanation for an individual applicant and does not indicate whether a feature raised or lowered a particular prediction.

## Model evaluation

The notebook reports accuracy, precision, recall, F1-score, a classification report, and a confusion matrix. It also includes 5-fold cross-validation using macro F1. Use the measured notebook results when describing model performance; do not assume that a high accuracy score alone makes the model suitable for real lending.

## Run locally

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

4. Start the application:

   \`\`\`bash
   streamlit run app.py
   \`\`\`

Keep the dataset and model files in the repository root next to \`app.py\`.

## Deploy on Streamlit Community Cloud

The application is deployed on Streamlit Community Cloud. To manage or redeploy it, open [Streamlit Community Cloud](https://share.streamlit.io/), sign in with the GitHub account that owns this repository, and select this app. New commits to the connected branch should trigger a redeployment.

## Limitations and responsible use

This is an educational demonstration, not a production credit-scoring system. Predictions and probabilities are estimates, not guarantees. Unusual values outside the training data may produce less reliable results. The model may reflect biases in its historical dataset and has not been established as fair, calibrated, or suitable for real lending.

A real lending system requires independent validation, fairness and bias testing, calibration, security and privacy controls, regulatory review, appropriate explainability, and human oversight. Never use this demo as the sole basis for a real credit decision.
