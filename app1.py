#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import pandas as pd
import joblib
# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Alzheimer's Disease Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD SAVED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load("best_rf.pkl")
    features = joblib.load("feature_names.pkl")
    preprocessing = joblib.load("preprocessing.pkl")

    return model, features, preprocessing


try:
    model, features, preprocessing = load_model()

    LB = preprocessing["lower_bounds"]
    UB = preprocessing["upper_bounds"]
    continuous_cols = preprocessing["continuous_cols"]

except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 35px;
    font-weight: bold;
    color: #17365d;
    text-align: center;
}

.sub-title {
    font-size: 17px;
    color: #526477;
    text-align: center;
}

.section-title {
    color: #17365d;
    font-size: 23px;
    font-weight: bold;
}

div.stButton > button {
    background-color: #1769aa;
    color: white;
    height: 50px;
    width: 100%;
    border-radius: 10px;
    font-size: 17px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #104e80;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("🧠 Alzheimer AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Patient Prediction",
        "About Project"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Machine Learning Model: "
    "Tuned Random Forest"
)


# ==========================================
# 5. HOME PAGE
# ==========================================

if page == "Home":

    st.markdown(
        '<p class="main-title">'
        'Alzheimer’s Disease Classification'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-title">'
        'Machine Learning Based Classification System'
        '</p>',
        unsafe_allow_html=True
    )

    st.image(
        "https://images.unsplash.com/photo-1559757175-0eb30cd8c063"
        "?auto=format&fit=crop&w=1200&q=80",
        use_container_width=True
    )

    st.markdown("## Project Overview")

    st.write("""
    This project uses Machine Learning techniques to
    analyze demographic, lifestyle, medical, clinical,
    cognitive and symptom-related information.

    The trained Random Forest model predicts the
    classification associated with Alzheimer's Disease.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Size", "2,149 Patients")
    col2.metric("Selected Model", "Random Forest")
    col3.metric("Test Accuracy", "94.88%")

    st.info(
        "Select Patient Prediction from the sidebar "
        "to enter patient details."
    )


# ==========================================
# 6. PATIENT PREDICTION PAGE
# ==========================================

elif page == "Patient Prediction":

    st.title("👨‍⚕️ Patient Information")

    st.write(
        "Enter the patient's details below "
        "to generate a model prediction."
    )

    st.warning(
        "This application is an educational prototype, "
        "not a medical diagnostic system."
    )

    input_data = {}

    with st.form("patient_form"):

        # ----------------------------------
        # DEMOGRAPHIC DETAILS
        # ----------------------------------

        st.markdown(
            '<p class="section-title">'
            '1. Demographic Details</p>',
            unsafe_allow_html=True
        )

        c1, c2 = st.columns(2)

        with c1:

            input_data["Age"] = st.number_input(
                "Age",
                min_value=60,
                max_value=90,
                value=65
            )

            input_data["Gender"] = st.selectbox(
                "Gender",
                [0, 1],
                format_func=lambda x:
                "Male" if x == 0 else "Female"
            )

            input_data["Ethnicity"] = st.selectbox(
                "Ethnicity",
                [0, 1, 2, 3],
                format_func=lambda x: {
                    0: "Caucasian",
                    1: "African American",
                    2: "Asian",
                    3: "Other"
                }[x]
            )

            input_data["EducationLevel"] = st.selectbox(
                "Education Level",
                [0, 1, 2, 3],
                format_func=lambda x: {
                    0: "None",
                    1: "High School",
                    2: "Bachelor's",
                    3: "Higher Education"
                }[x]
            )

        with c2:

            input_data["BMI"] = st.number_input(
                "BMI",
                15.0, 40.0, 25.0
            )

            input_data["Smoking"] = st.selectbox(
                "Smoking",
                [0, 1],
                format_func=lambda x:
                "No" if x == 0 else "Yes"
            )

            input_data["AlcoholConsumption"] = st.number_input(
                "Alcohol Consumption",
                0.0, 20.0, 5.0
            )

            input_data["PhysicalActivity"] = st.number_input(
                "Physical Activity (Hours)",
                0.0, 10.0, 5.0
            )

        st.divider()

        # ----------------------------------
        # LIFESTYLE FACTORS
        # ----------------------------------

        st.markdown(
            '<p class="section-title">'
            '2. Lifestyle Factors</p>',
            unsafe_allow_html=True
        )

        c1, c2 = st.columns(2)

        with c1:

            input_data["DietQuality"] = st.slider(
                "Diet Quality",
                0.0, 10.0, 5.0
            )

        with c2:

            input_data["SleepQuality"] = st.slider(
                "Sleep Quality",
                4.0, 10.0, 7.0
            )

        st.divider()

        # ----------------------------------
        # MEDICAL HISTORY
        # ----------------------------------

        st.markdown(
            '<p class="section-title">'
            '3. Medical History</p>',
            unsafe_allow_html=True
        )

        medical_features = [
            "FamilyHistoryAlzheimers",
            "CardiovascularDisease",
            "Diabetes",
            "Depression",
            "HeadInjury",
            "Hypertension"
        ]

        medical_labels = {
            "FamilyHistoryAlzheimers":
                "Family History of Alzheimer's",
            "CardiovascularDisease":
                "Cardiovascular Disease",
            "Diabetes": "Diabetes",
            "Depression": "Depression",
            "HeadInjury": "Head Injury",
            "Hypertension": "Hypertension"
        }

        c1, c2 = st.columns(2)

        for i, feature in enumerate(medical_features):

            with c1 if i % 2 == 0 else c2:

                input_data[feature] = st.selectbox(
                    medical_labels[feature],
                    [0, 1],
                    format_func=lambda x:
                    "No" if x == 0 else "Yes",
                    key=feature
                )

        st.divider()

        # ----------------------------------
        # CLINICAL MEASUREMENTS
        # ----------------------------------

        st.markdown(
            '<p class="section-title">'
            '4. Clinical Measurements</p>',
            unsafe_allow_html=True
        )

        clinical_features = {
            "SystolicBP": (90.0, 180.0, 120.0),
            "DiastolicBP": (60.0, 120.0, 80.0),
            "CholesterolTotal": (150.0, 300.0, 200.0),
            "CholesterolLDL": (50.0, 200.0, 100.0),
            "CholesterolHDL": (20.0, 100.0, 50.0),
            "CholesterolTriglycerides": (50.0, 400.0, 150.0)
        }

        c1, c2 = st.columns(2)

        for i, (feature, values) in enumerate(
            clinical_features.items()
        ):

            with c1 if i % 2 == 0 else c2:

                input_data[feature] = st.number_input(
                    feature,
                    min_value=values[0],
                    max_value=values[1],
                    value=values[2]
                )

        st.divider()

        # ----------------------------------
        # COGNITIVE ASSESSMENTS
        # ----------------------------------

        st.markdown(
            '<p class="section-title">'
            '5. Cognitive and Functional Assessments</p>',
            unsafe_allow_html=True
        )

        assessment_features = {
            "MMSE": (0.0, 30.0, 25.0),
            "FunctionalAssessment": (0.0, 10.0, 7.0),
            "ADL": (0.0, 10.0, 7.0)
        }

        c1, c2 = st.columns(2)

        for i, (feature, values) in enumerate(
            assessment_features.items()
        ):

            with c1 if i % 2 == 0 else c2:

                input_data[feature] = st.number_input(
                    feature,
                    min_value=values[0],
                    max_value=values[1],
                    value=values[2]
                )

        input_data["MemoryComplaints"] = st.selectbox(
            "Memory Complaints",
            [0, 1],
            format_func=lambda x:
            "No" if x == 0 else "Yes"
        )

        input_data["BehavioralProblems"] = st.selectbox(
            "Behavioral Problems",
            [0, 1],
            format_func=lambda x:
            "No" if x == 0 else "Yes"
        )

        st.divider()

        # ----------------------------------
        # SYMPTOMS
        # ----------------------------------

        st.markdown(
            '<p class="section-title">'
            '6. Symptoms</p>',
            unsafe_allow_html=True
        )

        symptoms = [
            "Confusion",
            "Disorientation",
            "PersonalityChanges",
            "DifficultyCompletingTasks",
            "Forgetfulness"
        ]

        c1, c2 = st.columns(2)

        for i, feature in enumerate(symptoms):

            with c1 if i % 2 == 0 else c2:

                input_data[feature] = st.selectbox(
                    feature,
                    [0, 1],
                    format_func=lambda x:
                    "No" if x == 0 else "Yes",
                    key=feature
                )

        st.divider()

        # ----------------------------------
        # SUBMIT BUTTON
        # ----------------------------------

        submit = st.form_submit_button(
            "🔍 Predict Classification",
            use_container_width=True
        )

    # ======================================
    # 7. MODEL PREDICTION
    # ======================================

    if submit:

        try:

            # Arrange inputs in training order
            input_df = pd.DataFrame(
                [input_data],
                columns=features
            )

            # Apply training outlier boundaries
            for col in continuous_cols:

                input_df[col] = input_df[col].clip(
                    lower=LB[col],
                    upper=UB[col]
                )

            # Predict class
            prediction = model.predict(input_df)[0]

            # Get class 1 probability
            classes = list(model.classes_)

            positive_index = classes.index(1)

            probability = model.predict_proba(
                input_df
            )[0][positive_index]

            # Display result
            st.divider()

            st.header("📊 Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                if prediction == 1:

                    st.error(
                        "Model classification: "
                        "Alzheimer's Disease"
                    )

                else:

                    st.success(
                        "Model classification: "
                        "No Alzheimer's Disease"
                    )

            with col2:

                st.metric(
                    "Class 1 Probability",
                    f"{probability * 100:.2f}%"
                )

            st.progress(float(probability))

            st.info(
                "This probability is the model's estimated "
                "probability for class 1, not a clinical "
                "risk score or confirmed diagnosis."
            )

            with st.expander("View Patient Input Details"):

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ==========================================
# 8. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.title("📌 About the Project")

    st.write("""
    ### Alzheimer's Disease Classification

    The main objective is to analyze demographic,
    lifestyle, medical, clinical and cognitive
    factors to classify Alzheimer's Disease.

    ### Dataset Information

    - Total Patients: 2,149
    - Age Range: 60–90 years
    - Target Variable: Diagnosis

    ### Machine Learning Models

    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Gradient Boosting

    ### Selected Model

    Tuned Random Forest Classifier.

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn
    - Joblib
    - Streamlit
    """)

    st.warning(
        "This project is for educational and research "
        "demonstration only. It is not validated for "
        "clinical decision-making."
    )

# ==========================================
# END OF APPLICATION
# ==========================================

