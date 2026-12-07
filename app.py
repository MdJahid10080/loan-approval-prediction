import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="LoanLens | Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "loan_approval_dataset.xls"
MODEL_PATH = BASE_DIR / "loan_approval_model.pkl"
TARGET = "loan_status"
ID_COLUMNS = ["loan_id", "Loan_ID", "id", "ID"]

# A clean dashboard-style theme with responsive Streamlit components.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: linear-gradient(135deg, #f5f8ff 0%, #f8fafc 48%, #eef7f5 100%); }
    [data-testid="stHeader"] { background: rgba(255,255,255,0); }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1180px; }
    .hero {
        padding: 2rem 2.2rem; border-radius: 24px; color: white;
        background: linear-gradient(115deg, #102a43 0%, #174a68 58%, #087e8b 100%);
        box-shadow: 0 16px 40px rgba(16,42,67,.16); margin-bottom: 1.3rem;
    }
    .hero-kicker { color: #a8e6df; text-transform: uppercase; letter-spacing: .14em;
        font-size: .75rem; font-weight: 800; margin-bottom: .65rem; }
    .hero h1 { color: white; font-size: clamp(2rem, 4vw, 3rem); line-height: 1.1;
        margin: 0 0 .65rem 0; font-weight: 800; }
    .hero p { color: #e0edf5; font-size: 1.02rem; margin: 0; max-width: 720px; }
    .metric-card {
        background: rgba(255,255,255,.88); border: 1px solid #e3ebf3;
        border-radius: 18px; padding: 1rem 1.2rem; min-height: 105px;
        box-shadow: 0 6px 20px rgba(31,55,78,.045);
    }
    .metric-label { color: #61758a; font-size: .78rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: .06em; }
    .metric-value { color: #15334b; font-size: 1.55rem; font-weight: 800; margin-top: .25rem; }
    .section-heading { color: #15334b; font-weight: 800; font-size: 1.35rem; margin: .4rem 0 .2rem; }
    .section-sub { color: #64788b; margin-bottom: 1rem; }
    div[data-testid="stForm"] {
        background: rgba(255,255,255,.92); border: 1px solid #e1eaf2;
        border-radius: 22px; padding: 1.25rem 1.35rem;
        box-shadow: 0 10px 28px rgba(31,55,78,.055);
    }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        border-radius: 12px; font-weight: 700; min-height: 3rem;
        background: linear-gradient(100deg, #087e8b, #0b6b82); border: 0;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(100deg, #076b76, #09566a); border: 0;
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4edf3; padding: 1rem;
        border-radius: 16px;
    }
    [data-testid="stSidebar"] { background: #102a43; }
    [data-testid="stSidebar"] * { color: #edf5fa; }
    [data-testid="stSidebar"] .sidebar-note { color: #102a43 !important; background: #ffffff; padding: 12px 14px; border-radius: 12px; font-weight: 600; line-height: 1.5; }
    [data-testid="stSidebar"] [data-testid="stMetric"] { background: #173b55; border-color: #31566d; }
    .result-panel {
        background: white; border: 1px solid #dce8ee; border-radius: 20px;
        padding: 1.25rem 1.5rem; box-shadow: 0 10px 30px rgba(31,55,78,.06);
    }
    .small-note { color: #718397; font-size: .83rem; }
    .hero { position: relative; overflow: hidden; }
    .hero:after { content: ""; position: absolute; width: 250px; height: 250px;
        right: -70px; top: -110px; border: 1px solid rgba(255,255,255,.18);
        border-radius: 50%; box-shadow: 0 0 0 28px rgba(255,255,255,.04),
        0 0 0 58px rgba(255,255,255,.035); pointer-events: none; }
    div[data-testid="stTabs"] button[role="tab"] { border-radius: 12px 12px 0 0;
        font-weight: 700; padding: .75rem 1rem; }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #087e8b; border-bottom: 3px solid #087e8b; }
    div[data-testid="stExpander"] { border: 1px solid #dce8ee;
        border-radius: 16px; background: rgba(255,255,255,.72); }
    [data-testid="stSidebar"] a:hover { background: rgba(255,255,255,.08); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Smart finance • Interactive ML demo</div>
      <h1>LoanLens</h1>
      <p>Explore a loan application with a Random Forest model. Add applicant details,
      run a prediction, and review the model's estimated class probabilities.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Educational demonstration only — not a lending decision, financial advice, "
    "or a guarantee of approval."
)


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
    st.error(
        "The model or dataset could not be loaded. Check that both files are in "
        "the repository root and that the saved model is compatible with the "
        "installed scikit-learn version."
    )
    st.stop()

if TARGET not in data.columns:
    st.error("The dataset is missing the loan_status target column.")
    st.stop()

feature_data = data.drop(
    columns=[TARGET] + [c for c in ID_COLUMNS if c in data.columns]
).copy()
encoded_reference = pd.get_dummies(feature_data, drop_first=True, dtype=int)
model_features = list(encoded_reference.columns)
expected_count = getattr(model, "n_features_in_", len(model_features))
saved_feature_names = getattr(model, "feature_names_in_", None)

if len(model_features) != expected_count:
    st.error(
        "The saved model and dataset have different feature counts. "
        "Use the exact dataset used to train the model."
    )
    st.stop()

if saved_feature_names is not None and list(saved_feature_names) != model_features:
    st.error(
        "The model feature names or order do not match the current dataset. "
        "Retrain and save the model using the notebook in this repository."
    )
    st.stop()

# Dashboard overview
metric_cols = st.columns(3)
metrics = [
    ("TRAINING RECORDS", f"{len(data):,}"),
    ("MODEL", "Random Forest"),
    ("MODEL INPUTS", f"{len(model_features)} features"),
]
for col, (label, value) in zip(metric_cols, metrics):
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

with st.sidebar:
    st.markdown("## 🏦 LoanLens")
    st.caption("Model dashboard")
    st.markdown("---")
    st.markdown("### About the model")
    st.write("**Algorithm**")
    st.write("Random Forest Classifier")
    st.write("**Dataset records**")
    st.write(f"{len(data):,}")
    st.write("**Input features**")
    st.write(f"{len(model_features)}")
    st.markdown("---")
    st.markdown(
        '<p class="sidebar-note">The model evaluates the entered details together. '
        'It does not apply a fixed rule that applicants with no assets must be rejected.</p>',
        unsafe_allow_html=True,
    )
    st.caption("Built as a learning project using Python, pandas and Streamlit.")
    st.markdown("---")
    st.markdown("### 🚀 Try a sample")
    sample_rows = {}
    for status in data[TARGET].dropna().astype(str).unique():
        matching = data[data[TARGET].astype(str).str.lower() == status.lower()]
        if not matching.empty:
            sample_rows[f"Example: {status.title()}"] = matching.iloc[0]
    sample_options = ["Custom application"] + list(sample_rows.keys())
    selected_sample = st.selectbox(
        "Load an example applicant",
        sample_options,
        help="Choose a sample to prefill the application form, or keep Custom application.",
        key="loanlens_sample_profile",
    )
    preset_row = sample_rows.get(selected_sample)
    if preset_row is not None:
        st.caption("Sample values loaded into the form below. You can edit any field.")
    else:
        st.caption("Enter your own applicant details in the workspace.")
    st.markdown("---")
    st.markdown(
        '<a href="https://github.com/MdJahid10080/loan-approval-prediction" '
        'target="_blank" rel="noopener noreferrer" '
        'style="display:block;text-align:center;padding:10px 12px;'
        'border:1px solid #4b7186;border-radius:10px;color:#a8e6df;'
        'font-weight:700;text-decoration:none;">💻 View Project on GitHub ↗</a>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-heading">Applicant workspace</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Build a profile, explore the sample scenarios, and see how the model responds. '
    'You can change every prefilled value before analysing.</div>',
    unsafe_allow_html=True,
)
st.info("💡 **New here?** Select an example applicant in the sidebar to explore the app without entering every value.")

# Keep all original dataset features, while grouping the fields into a guided form.
profile_columns = [
    c for c in feature_data.columns
    if c in ["no_of_dependents", "education", "self_employed"]
]
loan_columns = [
    c for c in feature_data.columns
    if c in ["income_annum", "loan_amount", "loan_term", "cibil_score"]
]
asset_columns = [
    c for c in feature_data.columns
    if c not in profile_columns and c not in loan_columns
]
# Include any future/unrecognised columns in the final section.
tabs = st.tabs(["👤 Applicant profile", "💳 Loan details", "🏠 Asset details"])

with st.form("loan_application_form"):
    values = {}

    for tab, columns in zip(tabs, [profile_columns, loan_columns, asset_columns]):
        with tab:
            if not columns:
                st.caption("No additional fields in this section.")
                continue
            input_cols = st.columns(2)
            for index, column in enumerate(columns):
                series = feature_data[column]
                label = column.replace("_", " ").title()
                with input_cols[index % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        default = (
                            float(preset_row[column])
                            if preset_row is not None and pd.notna(preset_row[column])
                            else float(series.median())
                        )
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
                        elif (
                            column == "no_of_dependents"
                            or "asset" in column
                            or "income" in column
                            or "loan_amount" in column
                        ):
                            args["min_value"] = 0.0
                            args["help"] = "This value cannot be negative."
                        values[column] = st.number_input(**args)
                    else:
                        options = sorted(series.dropna().astype(str).unique().tolist())
                        if not options:
                            st.error(f"No choices are available for {label}.")
                            st.stop()
                        preferred = (
                            str(preset_row[column])
                            if preset_row is not None and pd.notna(preset_row[column])
                            else options[0]
                        )
                        selected_index = options.index(preferred) if preferred in options else 0
                        values[column] = st.selectbox(label, options, index=selected_index)

    st.markdown("---")
    submitted = st.form_submit_button(
        "✨ Analyse loan application",
        type="primary",
        use_container_width=True,
    )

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
            elif (
                column == "no_of_dependents"
                or "asset" in column
                or "income" in column
                or "loan_amount" in column
            ) and value < 0:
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
        st.markdown("---")
        st.markdown('<div class="section-heading">Prediction dashboard</div>', unsafe_allow_html=True)

        if str(prediction).strip().lower() == "approved":
            st.success(f"### ✓ Predicted status: {prediction}")
        else:
            st.warning(f"### ! Predicted status: {prediction}")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(encoded_applicant)[0]
            probability_table = pd.DataFrame({
                "Loan status": model.classes_,
                "Estimated probability": probabilities,
            }).sort_values("Estimated probability", ascending=False)

            result_cols = st.columns([1, 1])
            with result_cols[0]:
                st.markdown("#### Estimated class probabilities")
                for _, row in probability_table.iterrows():
                    st.write(f"**{row['Loan status']}** · {row['Estimated probability']:.1%}")
                    st.progress(float(row["Estimated probability"]))
            with result_cols[1]:
                st.markdown("#### Quick summary")
                st.metric("Predicted outcome", str(prediction))
                st.metric(
                    "Highest class estimate",
                    f"{float(probability_table.iloc[0]['Estimated probability']):.1%}",
                )
                st.caption(
                    "This is the model's largest class probability, not a guarantee "
                    "or a measure of real-world lending certainty."
                )
        else:
            st.info("Probability estimates are not available for this model.")

        with st.expander("📊 What does the model consider?", expanded=False):
            st.write(
                "This chart shows global feature importance across the trained "
                "Random Forest. It is not a personalised explanation for this "
                "applicant and does not show whether a feature increased or "
                "decreased this individual prediction."
            )
            if hasattr(model, "feature_importances_"):
                importance = pd.DataFrame({
                    "Feature": model_features,
                    "Importance": model.feature_importances_,
                }).sort_values("Importance", ascending=False).head(10)
                importance["Feature"] = importance["Feature"].str.replace("_", " ").str.title()
                st.bar_chart(importance.set_index("Feature"))
            else:
                st.info("Feature importance is not available for this saved model.")

        with st.expander("🧾 Review applicant information", expanded=False):
            summary = pd.DataFrame({
                "Applicant detail": [c.replace("_", " ").title() for c in applicant.columns],
                "Entered value": [applicant.iloc[0][c] for c in applicant.columns],
            })
            st.dataframe(summary, use_container_width=True, hide_index=True)

        st.caption(
            "Probabilities are model estimates, not guarantees. Predictions may be "
            "less reliable for unusual values outside the training data. Do not use "
            "this demo as the sole basis for a real credit decision."
        )
    except Exception:
        st.error(
            "Prediction failed. Check that the saved model was trained with the "
            "same dataset, preprocessing, and feature columns."
        )

with st.expander("ℹ️ About this project"):
    st.markdown(
        "LoanLens uses one algorithm: **Random Forest Classifier**. The notebook "
        "performs data cleaning, pandas one-hot encoding, training, evaluation, "
        "cross-validation, and feature-importance analysis. The app aligns applicant "
        "inputs to the saved model's exact feature names and order. This remains an "
        "educational project, not a production lending system."
    )
