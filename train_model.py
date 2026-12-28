
import pandas as pd
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Load dataset
data = pd.read_csv("movies.csv")

data = data.dropna()

data["description"] = data["description"].apply(preprocess_text)
data["genre"] = data["genre"].str.strip().str.title()

print("Dataset loaded successfully!")
print("Total movies:", len(data))
print("\nGenre distribution:")
print(data["genre"].value_counts())


# Split dataset
X = data["description"]
y = data["genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Create machine learning pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        MultinomialNB(alpha=0.3)
    )
])


# Train model
print("\nTraining CineAI model...")

model.fit(X_train, y_train)


# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/movie_genre_model.pkl")

print("\nCineAI model trained successfully!")
print("Model saved in models/movie_genre_model.pkl")
