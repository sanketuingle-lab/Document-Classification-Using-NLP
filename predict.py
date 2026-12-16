
# DOCUMENT PREDICTION SYSTEM

import joblib
import re

# Load saved model
model = joblib.load("model/classifier.pkl")

# Load TF-IDF vectorizer
tfidf = joblib.load("model/tfidf.pkl")


# Clean input text
def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# Take document input
document = input("\nEnter your document: ")

# Clean document
cleaned_document = clean_text(document)

if not cleaned_document:
    print("Please enter valid text.")

else:

    # Convert text into numerical features
    features = tfidf.transform([cleaned_document])

    # Predict category
    prediction = model.predict(features)

    print("\nPredicted Category:", prediction[0])

    # Display probability
    probabilities = model.predict_proba(features)[0]

    print("\nCategory Probabilities:")

    for category, probability in zip(
        model.classes_, probabilities
    ):

        print(category, ":", round(probability * 100, 2), "%")
