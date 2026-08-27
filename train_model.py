import os
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# COLLECTIQ
# Payment Likelihood Model
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data"
MODEL_DIR = "model"

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# ============================================================
# 1. LOAD DATA
# ============================================================

print()
print("=" * 70)
print("          COLLECTIQ PAYMENT LIKELIHOOD MODEL")
print("=" * 70)


print()
print("Loading datasets...")


invoices = pd.read_csv(
    os.path.join(
        DATA_DIR,
        "invoices.csv"
    )
)


outcomes = pd.read_csv(
    os.path.join(
        DATA_DIR,
        "recovery_outcomes.csv"
    )
)


print(
    f"Invoices loaded: {len(invoices):,}"
)

print(
    f"Recovery outcomes loaded: {len(outcomes):,}"
)


# ============================================================
# 2. FILTER OVERDUE INVOICES
# ============================================================

print()
print("Filtering overdue invoices...")


overdue_invoices = invoices[
    invoices["invoice_status"] == "OVERDUE"
].copy()


print(
    f"Overdue invoices: "
    f"{len(overdue_invoices):,}"
)


# ============================================================
# 3. MERGE WITH OUTCOMES
# ============================================================

print()
print("Joining invoice data with payment outcomes...")


dataset = overdue_invoices.merge(
    outcomes[
        [
            "invoice_id",
            "payment_received"
        ]
    ],
    on="invoice_id",
    how="inner"
)


print(
    f"Training records: "
    f"{len(dataset):,}"
)


# ============================================================
# 4. TARGET VARIABLE
# ============================================================

# payment_received:
#
# 1 = customer paid
# 0 = customer did not pay
#
# This is the target that the model learns to predict.


dataset["target"] = (
    dataset["payment_received"]
    .astype(int)
)


print()
print("TARGET DISTRIBUTION")
print("-" * 70)


target_counts = (
    dataset["target"]
    .value_counts()
)


target_percentages = (
    dataset["target"]
    .value_counts(
        normalize=True
    )
    * 100
)


print(
    f"Did not pay: "
    f"{target_counts.get(0, 0):,} "
    f"({target_percentages.get(0, 0):.2f}%)"
)


print(
    f"Paid:        "
    f"{target_counts.get(1, 0):,} "
    f"({target_percentages.get(1, 0):.2f}%)"
)


# ============================================================
# 5. FEATURES
# ============================================================

# IMPORTANT:
#
# We deliberately DO NOT use:
#
# payment_received
# recovered_amount
# recovery_time_hours
# promise_fulfilled
#
# because these happen after the prediction.
#
# Using them would cause data leakage.


feature_columns = [

    "invoice_amount",

    "days_overdue",

    "payment_terms_days",

    "industry",

    "customer_type",

    "previous_invoice_count",

    "previous_paid_count",

    "historical_paid_ratio",

    "average_payment_delay",

    "previous_dispute_count",

    "po_match"
]


X = dataset[
    feature_columns
].copy()


y = dataset[
    "target"
].copy()


# ============================================================
# 6. IDENTIFY FEATURE TYPES
# ============================================================

numeric_features = [

    "invoice_amount",

    "days_overdue",

    "payment_terms_days",

    "previous_invoice_count",

    "previous_paid_count",

    "historical_paid_ratio",

    "average_payment_delay",

    "previous_dispute_count"
]


categorical_features = [

    "industry",

    "customer_type",

    "po_match"
]


# ============================================================
# 7. PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(

    transformers=[

        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),

        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 8. TRAIN / TEST SPLIT
# ============================================================

print()
print("Creating train/test split...")


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print(
    f"Training records: "
    f"{len(X_train):,}"
)


print(
    f"Testing records:  "
    f"{len(X_test):,}"
)


# ============================================================
# 9. LOGISTIC REGRESSION
# ============================================================

print()
print("=" * 70)
print("MODEL 1: LOGISTIC REGRESSION")
print("=" * 70)


logistic_model = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        )
    ]
)


logistic_model.fit(
    X_train,
    y_train
)


logistic_predictions = (
    logistic_model.predict(
        X_test
    )
)


logistic_probabilities = (
    logistic_model.predict_proba(
        X_test
    )[:, 1]
)


# ============================================================
# 10. RANDOM FOREST
# ============================================================

print()
print("=" * 70)
print("MODEL 2: RANDOM FOREST")
print("=" * 70)


random_forest_model = Pipeline(

    steps=[

        (
            "preprocessor",
            preprocessor
        ),

        (
            "classifier",
            RandomForestClassifier(

                n_estimators=300,

                max_depth=12,

                min_samples_leaf=5,

                class_weight="balanced",

                random_state=42,

                n_jobs=-1
            )
        )
    ]
)


random_forest_model.fit(
    X_train,
    y_train
)


random_forest_predictions = (
    random_forest_model.predict(
        X_test
    )
)


random_forest_probabilities = (
    random_forest_model.predict_proba(
        X_test
    )[:, 1]
)


# ============================================================
# 11. EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    y_true,
    predictions,
    probabilities
):

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities
    )

    matrix = confusion_matrix(
        y_true,
        predictions
    )


    print()
    print(
        f"{model_name}"
    )

    print("-" * 70)

    print(
        f"Accuracy:   {accuracy:.4f}"
    )

    print(
        f"Precision:  {precision:.4f}"
    )

    print(
        f"Recall:     {recall:.4f}"
    )

    print(
        f"F1 Score:   {f1:.4f}"
    )

    print(
        f"ROC-AUC:    {roc_auc:.4f}"
    )

    print()
    print("Confusion Matrix:")

    print(
        matrix
    )

    print()
    print("Classification Report:")

    print(
        classification_report(
            y_true,
            predictions,
            target_names=[
                "Did Not Pay",
                "Paid"
            ],
            zero_division=0
        )
    )


    return {

        "model": model_name,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "roc_auc": roc_auc
    }


# ============================================================
# 12. EVALUATE BOTH MODELS
# ============================================================

logistic_metrics = evaluate_model(

    "LOGISTIC REGRESSION",

    y_test,

    logistic_predictions,

    logistic_probabilities
)


random_forest_metrics = evaluate_model(

    "RANDOM FOREST",

    y_test,

    random_forest_predictions,

    random_forest_probabilities
)


# ============================================================
# 13. SELECT BEST MODEL
# ============================================================

print()
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)


results = pd.DataFrame([

    logistic_metrics,

    random_forest_metrics

])


print(
    results.to_string(
        index=False
    )
)


# We prioritize ROC-AUC because this is a probability-ranking
# problem rather than simply a yes/no classification problem.

if (
    random_forest_metrics["roc_auc"]
    >=
    logistic_metrics["roc_auc"]
):

    best_model = random_forest_model

    best_name = "Random Forest"

    best_metrics = random_forest_metrics

else:

    best_model = logistic_model

    best_name = "Logistic Regression"

    best_metrics = logistic_metrics


print()
print(
    f"BEST MODEL: {best_name}"
)


print(
    f"ROC-AUC: "
    f"{best_metrics['roc_auc']:.4f}"
)


# ============================================================
# 14. SAVE BEST MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "payment_likelihood_model.joblib"
)


joblib.dump(
    best_model,
    model_path
)


print()
print(
    f"Model saved to:"
)

print(
    model_path
)


# ============================================================
# 15. SAVE METRICS
# ============================================================

metrics_path = os.path.join(
    MODEL_DIR,
    "model_metrics.json"
)


metrics_output = {

    "best_model":
        best_name,

    "logistic_regression":
        logistic_metrics,

    "random_forest":
        random_forest_metrics,

    "training_records":
        len(X_train),

    "testing_records":
        len(X_test),

    "features":
        feature_columns
}


with open(
    metrics_path,
    "w"
) as file:

    json.dump(
        metrics_output,
        file,
        indent=4
    )


print(
    f"Metrics saved to:"
)

print(
    metrics_path
)


# ============================================================
# 16. SAVE TEST PREDICTIONS
# ============================================================

test_results = X_test.copy()

test_results[
    "actual_payment"
] = y_test.values


test_results[
    "predicted_payment"
] = best_model.predict(
    X_test
)


test_results[
    "payment_probability"
] = best_model.predict_proba(
    X_test
)[:, 1]


predictions_path = os.path.join(
    MODEL_DIR,
    "test_predictions.csv"
)


test_results.to_csv(
    predictions_path,
    index=False
)


print(
    f"Test predictions saved to:"
)

print(
    predictions_path
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("             MODEL TRAINING COMPLETE")
print("=" * 70)

print()
print("Files created:")

print(
    "model/payment_likelihood_model.joblib"
)

print(
    "model/model_metrics.json"
)

print(
    "model/test_predictions.csv"
)

print()