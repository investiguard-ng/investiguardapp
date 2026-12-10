
import streamlit as st
import joblib
import re
import html
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="InvestiGuard",
    page_icon="🛡️",
    layout="centered"
)


# ==========================================
# 2. LOAD MODEL AND VECTORIZER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():

    model = joblib.load(
        BASE_DIR / "logistic_regression_model.pkl"
    )

    vectorizer = joblib.load(
        BASE_DIR / "tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_model()


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = html.unescape(text)

    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " urltoken ",
        text
    )

    text = re.sub(r"\s+", " ", text)

    text = text.strip()

    return text


# ==========================================
# 4. APPLICATION INTERFACE
# ==========================================

st.title("🛡️ InvestiGuard")

st.subheader("Fake Investment & Ponzi Scheme Detector")

st.write(
    "Analyse investment messages using machine learning "
    "to identify potentially suspicious investment offers."
)

st.divider()


# User input

message = st.text_area(
    "Enter an investment message",
    placeholder="Paste an investment message here...",
    height=200
)


# ==========================================
# 5. MAKE PREDICTIONS
# ==========================================

if st.button(
    "Analyse Investment Message",
    type="primary",
    use_container_width=True
):

    if not message.strip():

        st.warning("Please enter an investment message.")

    else:

        # Preprocess the message
        cleaned_message = clean_text(message)

        # Convert text into TF-IDF features
        message_tfidf = vectorizer.transform(
            [cleaned_message]
        )

        # Check whether the model recognises any features
        if message_tfidf.nnz == 0:

            st.warning(
                "Insufficient recognisable text. "
                "Please provide a more detailed message."
            )

        else:

            # Predict the class
            prediction = model.predict(message_tfidf)[0]

            # Retrieve estimated class probabilities
            probabilities = model.predict_proba(
                message_tfidf
            )[0]

            lower_risk = probabilities[0]
            high_risk = probabilities[1]

            st.divider()

            st.subheader("Analysis Results")

            # Display classification
            if prediction == 1:

                st.error(
                    "🚨 High Risk - Potential Scam"
                )

                st.write(
                    "The message contains patterns "
                    "associated with suspicious investment "
                    "schemes in the training dataset."
                )

            else:

                st.info(
                    "Lower Risk - Not Verified"
                )

                st.write(
                    "The model classified this message "
                    "as lower risk. This does not establish "
                    "that the investment is legitimate."
                )

            # Display model scores
            col1, col2 = st.columns(2)

            col1.metric(
                "Lower Risk Score",
                f"{lower_risk:.2%}"
            )

            col2.metric(
                "High Risk Score",
                f"{high_risk:.2%}"
            )

            st.write("High Risk Model Score")

            st.progress(float(high_risk))

            # Warn about borderline predictions
            if 0.40 <= high_risk <= 0.60:

                st.warning(
                    "Borderline prediction: the model "
                    "is uncertain about this message. "
                    "Further investigation is recommended."
                )


# ==========================================
# 6. ABOUT THE MODEL
# ==========================================

with st.expander("About the Model"):

    st.write("""
    **Classification Algorithm:** Logistic Regression

    **Feature Extraction:** TF-IDF

    **Original Synthetic Dataset:** 1,200 observations

    **External Evaluation Dataset:** 99 observations

    **Synthetic Validation Accuracy:** 100%

    **External Evaluation Accuracy:** 70.71%

    **High-Risk Precision:** 85.25%

    **High-Risk Recall:** 72.22%

    **High-Risk F1-score:** 78.20%
    """)

    st.write(
        "The model was trained on synthetic data and "
        "evaluated against a separately collected dataset. "
        "It may misclassify unfamiliar investment messages."
    )


# ==========================================
# 7. DISCLAIMER AND FOOTER
# ==========================================

st.divider()

st.caption(
    "Disclaimer: ScamShield NG is an experimental "
    "machine learning risk-screening tool. Model scores "
    "are not verified probabilities of fraud. Always "
    "independently verify investment opportunities."
)

st.caption(
    "Developed as a TechCrush Africa Group 4 AI/ML Capstone Project."
)
