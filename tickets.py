
# AI-assisted (ChatGPT), checked by me.

import sys
import re
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# AI-assisted (ChatGPT), checked by me.

def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])


# AI-assisted (ChatGPT), checked by me.

def train_and_evaluate(df):
    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = build_text_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 3)
    }

    return model, metrics, X_test, y_test


# AI-assisted (ChatGPT), checked by me.

def top_words(model, category, n=5):
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]

    features = tfidf.get_feature_names_out()
    class_index = list(nb.classes_).index(category)

    scores = nb.feature_log_prob_[class_index]

    ranked = sorted(
        zip(features, scores),
        key=lambda item: (-item[1], item[0])
    )

    return [word for word, score in ranked[:n]]


# AI-assisted (ChatGPT), checked by me.

def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()
    probability = round(float(probabilities[best_index]), 2)

    category = model.classes_[best_index]

    if probability < min_confidence:
        category = "needs_human"

    return category, probability

