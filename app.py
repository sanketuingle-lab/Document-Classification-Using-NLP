
# DOCUMENT CLASSIFICATION WEB APPLICATION

import streamlit as st
import joblib
import re

# Load model
model = joblib.load("model/classifier.pkl")

# Load TF-IDF
tfidf = joblib.load("model/tfidf.pkl")


# Text preprocessing
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# Page settings
st.set_page_config(
    page_title="Document Classification",
    page_icon="📄",
    layout="centered"
)


# Project heading
st.title("Document Classification Using NLP")

st.write(
    "Automatically classify documents "
    "using Natural Language Processing "
    "and Machine Learning."
)

st.divider()


# User document input
document = st.text_area(
    "Enter your document here:",
    height=180,
    placeholder="Write or paste your document..."
)


# Classification button
if st.button("Classify Document"):

    if document.strip():

        cleaned = clean_text(document)

        if not cleaned:

            st.warning("Please enter valid text.")

        else:

            # TF-IDF conversion
            features = tfidf.transform([cleaned])

            # Prediction
            prediction = model.predict(features)[0]

            # Prediction probabilities
            probabilities = model.predict_proba(features)[0]

            st.success(
                "Predicted Category: " + prediction
            )

            st.subheader("Category Probabilities")

            for category, probability in zip(
                model.classes_, probabilities
            ):

                st.write(
                    f"{category}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

    else:

        st.warning("Please enter a document.")

st.divider()

st.caption("Mini Project | NLP | Machine Learning")
