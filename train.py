# PART 1: IMPORTS

import os
import json
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.model_selection import StratifiedKFold, cross_val_score


# PART 2: FEATURE COLUMNS

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


# PART 3: SPLIT DATA

def split_data(df, features=FEATURES):
    X = df[features]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )


# PART 4: BUILD MODEL PIPELINE

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

# PART 5: EVALUATE MODEL

def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }

# PART 6: GROUP FAIRNESS REPORT

def group_report(y_true, y_pred, groups):
    df = pd.DataFrame({
        "actual": y_true,
        "predicted": y_pred,
        "group": groups
    })

    rows = []

    for group, data in df.groupby("group"):
        actual = data["actual"]
        predicted = data["predicted"]

        churners = (actual == 1).sum()

        recall = (
            ((actual == 1) & (predicted == 1)).sum() / churners
            if churners > 0 else 0.0
        )

        rows.append({
            "group": group,
            "customers": len(data),
            "actual_churn_pct": round(actual.mean() * 100, 1),
            "predicted_churn_pct": round(predicted.mean() * 100, 1),
            "recall": round(recall, 3)
        })

    return pd.DataFrame(rows).set_index("group").sort_index()

# PART 7: MAIN FUNCTION

def main():

    # Load cleaned customer data
    df = pd.read_csv("out/customers_clean.csv")

    # Split data
    X_train, X_test, y_train, y_test = split_data(df)

    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))

    # Define models
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}

    # Train and evaluate models
    for name, model in models.items():

        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results[name] = evaluate(pipe, X_test, y_test)

        print(name, results[name])

    # Leakage experiment
    leak_features = FEATURES + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = split_data(
        df, leak_features
    )

    leak_categories = CATEGORICAL + ["final_bill_raised"]

    leak_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        categorical=leak_categories
    )

    leak_pipe.fit(X_train_leak, y_train_leak)

    results["leakage"] = evaluate(
        leak_pipe, X_test_leak, y_test_leak
    )

    print("leakage run:", results["leakage"])

    # Cross-validation
    balanced_pipe = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        balanced_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(f"CV F1: {scores.mean():.3f} +/- {scores.std():.3f}")

    # Fairness report
    balanced_pipe.fit(X_train, y_train)
    predictions = balanced_pipe.predict(X_test)

    fairness = group_report(
        y_test,
        predictions,
        df.loc[X_test.index, "area_type"]
    )

    print("\nFairness Report:")
    print(fairness)

    # Save results
    os.makedirs("out", exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(results, file, indent=4)

if __name__ == "__main__":
    main()

    # PART 6: GROUP FAIRNESS REPORT

def group_report(y_true, y_pred, groups):
    df = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group, data in df.groupby("group"):
        actual = data["actual"]
        predicted = data["predicted"]

        churners = (actual == 1).sum()

        recall = (
            ((actual == 1) & (predicted == 1)).sum() / churners
            if churners > 0 else 0.0
        )

        rows.append({
            "group": group,
            "customers": len(data),
            "actual_churn_pct": round(actual.mean() * 100, 1),
            "predicted_churn_pct": round(predicted.mean() * 100, 1),
            "recall": round(recall, 3)
        })

    return pd.DataFrame(rows).set_index("group").sort_index()        