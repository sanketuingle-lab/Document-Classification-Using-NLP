
# ==========================================
# DOCUMENT CLASSIFICATION USING NLP
# ==========================================

# 1. Import libraries

import pandas as pd
import re
import os
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 2. Load dataset

data = pd.read_csv("dataset/data.csv")

print("Dataset Loaded Successfully!")

print(data.head())

print("\nCategory Count:")
print(data["category"].value_counts())

# 3. Clean text

def clean_text(text):

    text = str(text).lower()

    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


data["text"] = data["text"].apply(clean_text)

# Remove empty documents
data = data[data["text"] != ""]

# 4. Separate text and category

X = data["text"]
y = data["category"]

# 5. Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Documents:", len(X_train))
print("Testing Documents:", len(X_test))

# 6. TF-IDF feature extraction

tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Feature Extraction Completed!")

# 7. Train Naive Bayes model

model = MultinomialNB()

model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed!")

# 8. Model prediction on test data

y_pred = model.predict(X_test_tfidf)

# 9. Model evaluation

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")

print(classification_report(y_test, y_pred))

# 10. Confusion Matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(xticks_rotation=45)

plt.title("Document Classification")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()

# 11. Save trained model

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/classifier.pkl")

joblib.dump(tfidf, "model/tfidf.pkl")

print("\nModel Saved Successfully!")

print("\nAll Training Steps Completed!")
