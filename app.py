
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MediPredict | AI Health Insights",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS - PROFESSIONAL THEME
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --ivory: #F5F7F6;
    --sage: #E5F0EB;
    --green: #287A68;
    --forest: #173F38;
    --peach: #E8F0EC;
    --text: #293C37;
    --muted: #73817C;
    --white: #FFFFFF;
    --border: #DDE7E2;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--ivory);
}

/* Typography */

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--forest) !important;
    font-weight: 750 !important;
    letter-spacing: -0.5px;
}

p, label {
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stMarkdownContainer"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #173F38 0%, #102F2B 100%);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #D4E5DE !important;
}

[data-testid="stSidebar"] hr {
    border-color: #42675D;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 8px;
    padding: 5px 8px;
    transition: background 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.10);
}

/* Main spacing */

.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Buttons */

div.stButton > button,
div.stFormSubmitButton > button {
    background: var(--green);
    color: white;
    border: 1px solid var(--green);
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-family: 'DM Sans', sans-serif;
    font-weight: 700;
    transition: all 0.2s ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: var(--forest);
    border-color: var(--forest);
    color: white;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(23, 63, 56, 0.15);
}

div.stDownloadButton > button {
    background: #E5F0EB;
    color: var(--forest);
    border: 1px solid #C9DDD3;
    border-radius: 10px;
    font-weight: 700;
}

div.stDownloadButton > button:hover {
    background: #D5E8DF;
    color: var(--forest);
    border-color: #AFCFC0;
}

/* Metric cards */

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(23, 63, 56, 0.035);
}

div[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: var(--forest);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

div[data-testid="stMetricDelta"] {
    font-size: 0.8rem;
}

/* Forms */

[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid var(--border);
    box-shadow: 0 3px 14px rgba(23, 63, 56, 0.035);
}

/* Input fields */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    border-radius: 9px;
}

.stNumberInput input:focus,
.stTextInput input:focus {
    border-color: var(--green);
    box-shadow: 0 0 0 1px var(--green);
}

[data-testid="stWidgetLabel"] p {
    color: var(--text);
    font-weight: 600;
    font-size: 0.9rem;
}

/* Data tables */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* Custom dashboard hero */

.hero {
    background: linear-gradient(115deg, #173F38 0%, #287A68 100%);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 7px 22px rgba(23, 63, 56, 0.12);
}

.hero h1 {
    color: white !important;
    font-size: 2.25rem;
    margin-bottom: 10px;
    font-weight: 800 !important;
}

.hero p {
    color: #E2F0E9;
    font-size: 1.02rem;
}

.section-label {
    color: var(--green);
    font-size: 0.76rem;
    font-weight: 800;
    letter-spacing: 1.8px;
    text-transform: uppercase;
}

/* Disease module cards */

.module-card {
    background: white;
    padding: 24px;
    border-radius: 15px;
    border: 1px solid var(--border);
    min-height: 190px;
    box-shadow: 0 3px 13px rgba(23, 63, 56, 0.035);
    transition: all 0.2s ease;
}

.module-card:hover {
    border-color: #A9CBBE;
    box-shadow: 0 7px 20px rgba(23, 63, 56, 0.08);
    transform: translateY(-3px);
}

.module-icon {
    font-size: 2rem;
    margin-bottom: 12px;
}

.module-card h3 {
    font-size: 1.15rem;
    margin-bottom: 8px;
}

.module-card p {
    color: var(--muted);
    font-size: 0.91rem;
    line-height: 1.6;
}

.small-note {
    color: var(--muted);
    font-size: 0.85rem;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 11px;
    border: 1px solid var(--border);
}

/* Progress bars */

[data-testid="stProgressBar"] > div > div {
    background-color: var(--green);
    border-radius: 10px;
}

/* Dividers */

hr {
    border-color: var(--border);
}

/* Footer */

.footer {
    text-align: center;
    padding: 20px 10px;
    color: var(--muted);
    font-size: 0.85rem;
}

.footer p {
    color: var(--muted);
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODELS AND PREPROCESSORS
# ==========================================

@st.cache_resource
def load_project_files():

    files = {}

    required_files = {
        "heart_model": "models/heart_best_model.pkl",
        "heart_preprocessor": "models/heart_preprocessed.pkl",
        "diabetes_model": "models/diabetes_best_model.pkl",
        "diabetes_preprocessor": "models/diabetes_preprocessed.pkl",
        "cancer_model": "models/cancer_best_model.pkl",
        "cancer_preprocessor": "models/cancer_preprocessed.pkl"
    }

    for key, path in required_files.items():

        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")

        files[key] = joblib.load(path)

    return files


# ==========================================
# LOAD DATASETS
# ==========================================

@st.cache_data
def load_datasets():

    return {
        "cancer": pd.read_csv("datasets/cancer.csv"),
        "diabetes": pd.read_csv("datasets/diabetes.csv"),
        "heart": pd.read_csv("datasets/heart.csv")
    }


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown(
    "<h1 style='color:white !important;'>🩺 MediPredict</h1>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='color:#E1EEE4;'>AI-Powered Health Insights</p>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "EXPLORE",
    [
        "Dashboard",
        "Heart Disease",
        "Diabetes",
        "Breast Cancer",
        "Model Performance",
        "Prediction History"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### About")

st.sidebar.write(
    "An educational machine learning project "
    "exploring disease classification."
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Built with Python • Scikit-learn • Streamlit"
)


# ==========================================
# LOAD PROJECT FILES
# ==========================================

try:

    project_files = load_project_files()
    datasets = load_datasets()

except Exception as error:

    st.error(f"Unable to load project files: {error}")

    st.info(
        "Check that all six model and preprocessing files "
        "are present in the models folder."
    )

    st.stop()


# ==========================================
# COMMON FUNCTIONS
# ==========================================

def make_prediction(model, preprocessor, input_data):

    input_df = pd.DataFrame([input_data])

    processed_data = preprocessor.transform(input_df)

    prediction = int(model.predict(processed_data)[0])

    probabilities = model.predict_proba(processed_data)[0]

    classes = list(model.classes_)

    confidence = float(
        probabilities[classes.index(prediction)]
    )

    return prediction, confidence, probabilities, classes


def save_history(disease, prediction, confidence):

    st.session_state.history.append({
        "Date & Time": datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        ),
        "Disease": disease,
        "Prediction": prediction,
        "Confidence": f"{confidence * 100:.2f}%"
    })


def display_prediction(result, confidence, description):

    st.markdown("---")

    st.subheader("✨ Prediction Result")

    col1, col2 = st.columns([1, 2])

    with col1:

        st.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

    with col2:

        st.success(result)

        st.write(description)

    st.warning(
        "Educational prototype only. Model confidence is not "
        "clinical accuracy. This output is not a medical diagnosis "
        "and must not be used for medical decisions."
    )


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <p class="section-label" style="color:#D9EBDD;">
            MACHINE LEARNING PROJECT
        </p>
        <h1>Welcome to MediPredict 🌿</h1>
        <p>
            Explore intelligent disease classification through
            machine learning and interactive health insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        "<p class='section-label'>PROJECT OVERVIEW</p>",
        unsafe_allow_html=True
    )

    st.title("Your Project at a Glance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Disease Modules", "03", "Available")

    with col2:
        st.metric("ML Algorithms", "04", "Compared")

    with col3:
        st.metric(
            "Prediction Sessions",
            len(st.session_state.history),
            "Current session"
        )

    st.markdown("---")

    st.markdown(
        "<p class='section-label'>EXPLORE MODULES</p>",
        unsafe_allow_html=True
    )

    st.title("Disease Prediction Modules")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">❤️</div>
            <h3>Heart Disease</h3>
            <p>
                Explore classification using cardiovascular
                measurements and health indicators.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">🩸</div>
            <h3>Diabetes</h3>
            <p>
                Explore classification using glucose,
                BMI and other health measurements.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class="module-card">
            <div class="module-icon">🔬</div>
            <h3>Breast Cancer</h3>
            <p>
                Explore benign and malignant classification
                using cell measurement features.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        "<p class='section-label'>MODEL INFORMATION</p>",
        unsafe_allow_html=True
    )

    st.title("Machine Learning Algorithms")

    algorithms = [
        ("01", "Logistic Regression", "Linear classification"),
        ("02", "Support Vector Machine", "Boundary-based classification"),
        ("03", "Random Forest", "Ensemble learning"),
        ("04", "XGBoost", "Gradient boosting")
    ]

    for number, name, description in algorithms:

        with st.container(border=True):

            col1, col2 = st.columns([1, 5])

            with col1:
                st.markdown(f"### {number}")

            with col2:
                st.markdown(f"**{name}**")
                st.caption(description)

    st.info(
        "Choose a disease module from the sidebar to explore "
        "its interactive prediction interface."
    )


# ==========================================
# HEART DISEASE PREDICTION
# ==========================================

elif page == "Heart Disease":

    st.title("❤️ Heart Disease Prediction")

    st.caption(
        "Explore the heart disease classification model "
        "using the available health measurements."
    )

    with st.form("heart_form"):

        st.subheader("Patient Information")

        c1, c2, c3 = st.columns(3)

        with c1:

            age = st.number_input(
                "Age", 1, 120, 45
            )

            sex = st.selectbox(
                "Sex",
                [0, 1],
                format_func=lambda x:
                "Female (0)" if x == 0 else "Male (1)"
            )

            cp = st.selectbox(
                "Chest Pain Type", [1, 2, 3, 4]
            )

            trestbps = st.number_input(
                "Resting Blood Pressure",
                50, 250, 120
            )

        with c2:

            chol = st.number_input(
                "Cholesterol", 50, 700, 200
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                [0, 1]
            )

            restecg = st.selectbox(
                "Resting ECG", [0, 1, 2]
            )

            thalach = st.number_input(
                "Maximum Heart Rate",
                50, 250, 150
            )

        with c3:

            exang = st.selectbox(
                "Exercise Induced Angina", [0, 1]
            )

            oldpeak = st.number_input(
                "ST Depression",
                0.0, 10.0, 1.0, step=0.1
            )

            slope = st.selectbox(
                "Slope", [1, 2, 3]
            )

            ca = st.selectbox(
                "Number of Major Vessels", [0, 1, 2, 3]
            )

            thal = st.selectbox(
                "Thal", [3, 6, 7]
            )

        submit = st.form_submit_button(
            "Predict Heart Disease",
            use_container_width=True
        )

    if submit:

        input_data = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal
        }

        try:

            prediction, confidence, probabilities, classes = (
                make_prediction(
                    project_files["heart_model"],
                    project_files["heart_preprocessor"]["preprocessor"],
                    input_data
                )
            )

            result = (
                "Higher heart disease classification"
                if prediction == 1
                else "Lower heart disease classification"
            )

            display_prediction(
                result,
                confidence,
                "The model classified the entered measurements."
            )

            save_history(
                "Heart Disease", result, confidence
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# ==========================================
# DIABETES PREDICTION
# ==========================================

elif page == "Diabetes":

    st.title("🩸 Diabetes Prediction")

    st.caption(
        "Explore the diabetes classification model "
        "using patient health measurements."
    )

    with st.form("diabetes_form"):

        st.subheader("Patient Information")

        c1, c2 = st.columns(2)

        with c1:

            pregnancies = st.number_input(
                "Pregnancies", 0, 20, 1
            )

            glucose = st.number_input(
                "Glucose", 1, 300, 120
            )

            blood_pressure = st.number_input(
                "Blood Pressure", 1, 200, 70
            )

            skin_thickness = st.number_input(
                "Skin Thickness", 1, 100, 20
            )

        with c2:

            insulin = st.number_input(
                "Insulin", 1, 1000, 80
            )

            bmi = st.number_input(
                "BMI", 1.0, 80.0, 25.0
            )

            pedigree = st.number_input(
                "Diabetes Pedigree Function",
                0.0, 3.0, 0.5, step=0.01
            )

            age = st.number_input(
                "Age", 1, 120, 30
            )

        submit = st.form_submit_button(
            "Predict Diabetes",
            use_container_width=True
        )

    if submit:

        input_data = {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": pedigree,
            "Age": age
        }

        try:

            prediction, confidence, probabilities, classes = (
                make_prediction(
                    project_files["diabetes_model"],
                    project_files["diabetes_preprocessor"]["preprocessor"],
                    input_data
                )
            )

            result = (
                "Diabetes classification: Positive"
                if prediction == 1
                else "Diabetes classification: Negative"
            )

            display_prediction(
                result,
                confidence,
                "The model classified the entered measurements."
            )

            save_history(
                "Diabetes", result, confidence
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# ==========================================
# BREAST CANCER PREDICTION
# ==========================================

elif page == "Breast Cancer":

    st.title("🔬 Breast Cancer Prediction")

    st.caption(
        "Explore benign and malignant classification "
        "using the Wisconsin Breast Cancer dataset."
    )

    cancer_df = datasets["cancer"]

    cancer_features = [
        column for column in cancer_df.columns
        if column != "diagnosis"
    ]

    with st.form("cancer_form"):

        st.subheader("Diagnostic Measurements")

        st.info(
            "Initial values are dataset medians for testing "
            "the application. This is not a clinical interface."
        )

        input_data = {}

        columns = st.columns(3)

        for index, feature in enumerate(cancer_features):

            with columns[index % 3]:

                minimum = float(cancer_df[feature].min())
                maximum = float(cancer_df[feature].max())
                median = float(cancer_df[feature].median())

                step = max(
                    (maximum - minimum) / 100,
                    0.00001
                )

                input_data[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    min_value=minimum,
                    max_value=maximum,
                    value=median,
                    step=step,
                    format="%.5f"
                )

        submit = st.form_submit_button(
            "Predict Breast Cancer Classification",
            use_container_width=True
        )

    if submit:

        try:

            prediction, confidence, probabilities, classes = (
                make_prediction(
                    project_files["cancer_model"],
                    project_files["cancer_preprocessor"]["preprocessor"],
                    input_data
                )
            )

            result = (
                "Benign classification"
                if prediction == 1
                else "Malignant classification"
            )

            display_prediction(
                result,
                confidence,
                "The model classified the entered measurements."
            )

            save_history(
                "Breast Cancer", result, confidence
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.caption(
        "Compare four machine learning algorithms "
        "across the three disease datasets."
    )

    disease = st.selectbox(
        "Select Disease",
        ["Heart Disease", "Diabetes", "Breast Cancer"]
    )

    file_names = {
        "Heart Disease": "models/heart_model_comparison.csv",
        "Diabetes": "models/diabetes_model_comparison.csv",
        "Breast Cancer": "models/cancer_model_comparison.csv"
    }

    comparison_path = file_names[disease]

    if os.path.exists(comparison_path):

        results = pd.read_csv(comparison_path)

        st.subheader(f"{disease} — Algorithm Comparison")

        metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]

        best_row = results.loc[
            results["F1 Score"].idxmax()
        ]

        st.success(
            f"Highest F1-score in this comparison: "
            f"{best_row['Model']} "
            f"({best_row['F1 Score']:.2%})"
        )

        st.dataframe(
            results.style.format({
                "Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Recall": "{:.2%}",
                "F1 Score": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Performance Comparison")

        melted = results.melt(
            id_vars="Model",
            value_vars=metrics,
            var_name="Metric",
            value_name="Score"
        )

        chart_data = melted.pivot(
            index="Model",
            columns="Metric",
            values="Score"
        )

        st.bar_chart(chart_data)

        st.caption(
            "Metrics are based on the held-out test split. "
            "They do not establish clinical reliability."
        )

    else:

        st.warning(
            f"Comparison file not found: {comparison_path}"
        )


# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("📋 Prediction History")

    st.caption(
        "Review predictions generated during your current session."
    )

    if len(st.session_state.history) > 0:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download Prediction History",
            data=history_df.to_csv(index=False),
            file_name="medipredict_history.csv",
            mime="text/csv"
        )

        if st.button("🗑 Clear History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "No predictions yet. Visit a disease module "
            "to make your first prediction."
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <h3 style="color:#173F38;">🩺 MediPredict</h3>
    <p>AI-Powered Health Prediction System</p>
    <p>Developed using Python, Streamlit and Machine Learning.</p>
    <p>Educational prototype only • Not intended for medical diagnosis.</p>
</div>
""", unsafe_allow_html=True)
