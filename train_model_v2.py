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
# PAYMENT LIKELIHOOD MODEL - VERSION 2
# Feature Engineering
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
print("       COLLECTIQ PAYMENT LIKELIHOOD MODEL - V2")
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

customers = pd.read_csv(
    os.path.join(
        DATA_DIR,
        "customers.csv"
    )
)


print(
    f"Invoices loaded: {len(invoices):,}"
)

print(
    f"Customers loaded: {len(customers):,}"
)

print(
    f"Outcomes loaded: {len(outcomes):,}"
)


# ============================================================
# 2. FILTER OVERDUE INVOICES
# ============================================================

print()
print("Filtering overdue invoices...")

overdue = invoices[
    invoices["invoice_status"] == "OVERDUE"
].copy()


print(
    f"Overdue invoices: {len(overdue):,}"
)


# ============================================================
# 3. MERGE ONLY THE CURRENT INVOICE OUTCOME
# ============================================================

dataset = overdue.merge(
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
    f"Training records: {len(dataset):,}"
)


# ============================================================
# 4. CREATE BUSINESS FEATURES
# ============================================================

print()
print("Creating engineered features...")


# ------------------------------------------------------------
# Invoice age buckets
# ------------------------------------------------------------

dataset["overdue_bucket"] = pd.cut(
    dataset["days_overdue"],
    bins=[
        0,
        7,
        15,
        30,
        60,
        90,
        180
    ],
    labels=[
        "1_7",
        "8_15",
        "16_30",
        "31_60",
        "61_90",
        "91_180"
    ]
)


# ------------------------------------------------------------
# Log invoice amount
#
# Large invoices can have much larger numerical values.
# Log transformation helps linear models.
# ------------------------------------------------------------

dataset["log_invoice_amount"] = np.log1p(
    dataset["invoice_amount"]
)


# ------------------------------------------------------------
# Payment history strength
#
# Previous paid / previous invoices.
# This is already available at prediction time.
# ------------------------------------------------------------

dataset["historical_paid_ratio"] = (
    dataset["previous_paid_count"]
    /
    dataset["previous_invoice_count"]
)


dataset["historical_paid_ratio"] = (
    dataset["historical_paid_ratio"]
    .clip(0, 1)
)


# ------------------------------------------------------------
# Historical unpaid count
# ------------------------------------------------------------

dataset["previous_unpaid_count"] = (

    dataset["previous_invoice_count"]

    - dataset["previous_paid_count"]
)


# ------------------------------------------------------------
# Delay relative to payment terms
#
# Example:
#
# 30-day terms + 30 days overdue
# means the invoice is 60 days from issuance.
# ------------------------------------------------------------

dataset["delay_vs_terms_ratio"] = (

    dataset["days_overdue"]

    /
    dataset["payment_terms_days"]
)


# ------------------------------------------------------------
# Combined dispute pressure
# ------------------------------------------------------------

dataset["dispute_pressure"] = (

    dataset["previous_dispute_count"]

    /
    (
        dataset["previous_invoice_count"]
        + 1
    )
)


# ------------------------------------------------------------
# Payment delay pressure
# ------------------------------------------------------------

dataset["delay_pressure"] = (

    dataset["average_payment_delay"]

    +
    dataset["days_overdue"]
)


# ------------------------------------------------------------
# Customer history score
#
# This is derived entirely from historical observable
# information, rather than using payment_reliability.
# ------------------------------------------------------------

dataset["customer_history_score"] = (

    0.60
    * dataset["historical_paid_ratio"]

    -

    0.15
    * dataset["dispute_pressure"]

    -

    0.10
    * (
        dataset["average_payment_delay"]
        / 30
    )

)


dataset["customer_history_score"] = (
    dataset["customer_history_score"]
    .clip(0, 1)
)


# ============================================================
# 5. TARGET
# ============================================================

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
# 6. FEATURES
# ============================================================

feature_columns = [

    # Invoice
    "invoice_amount",
    "log_invoice_amount",
    "days_overdue",
    "payment_terms_days",
    "delay_vs_terms_ratio",

    # Customer history
    "previous_invoice_count",
    "previous_paid_count",
    "historical_paid_ratio",
    "previous_unpaid_count",
    "average_payment_delay",
    "previous_dispute_count",
    "dispute_pressure",
    "customer_history_score",

    # Context
    "industry",
    "customer_type",

    # Invoice exception
    "po_match"
]


X = dataset[
    feature_columns
].copy()

y = dataset[
    "target"
].copy()


# ============================================================
# 7. FEATURE TYPES
# ============================================================

numeric_features = [

    "invoice_amount",
    "log_invoice_amount",
    "days_overdue",
    "payment_terms_days",
    "delay_vs_terms_ratio",

    "previous_invoice_count",
    "previous_paid_count",
    "historical_paid_ratio",
    "previous_unpaid_count",

    "average_payment_delay",
    "previous_dispute_count",
    "dispute_pressure",
    "customer_history_score"
]


categorical_features = [

    "industry",
    "customer_type",
    "po_match"
]


# ============================================================
# 8. PREPROCESSOR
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
# 9. TRAIN / TEST SPLIT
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
# 10. LOGISTIC REGRESSION
# ============================================================

print()
print("=" * 70)
print("MODEL 1: LOGISTIC REGRESSION V2")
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
                max_iter=3000,
                class_weight="balanced",
                C=0.5,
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
# 11. RANDOM FOREST
# ============================================================

print()
print("=" * 70)
print("MODEL 2: RANDOM FOREST V2")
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

                n_estimators=400,

                max_depth=10,

                min_samples_leaf=8,

                max_features="sqrt",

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
# 12. EVALUATION
# ============================================================

def evaluate_model(
    name,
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
    print(name)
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
    print(matrix)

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

        "model": name,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "roc_auc": roc_auc
    }


logistic_metrics = evaluate_model(

    "LOGISTIC REGRESSION V2",

    y_test,

    logistic_predictions,

    logistic_probabilities
)


random_forest_metrics = evaluate_model(

    "RANDOM FOREST V2",

    y_test,

    random_forest_predictions,

    random_forest_probabilities
)


# ============================================================
# 13. MODEL COMPARISON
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


# ROC-AUC is our primary selection metric.

if (
    random_forest_metrics["roc_auc"]
    >=
    logistic_metrics["roc_auc"]
):

    best_model = random_forest_model

    best_name = "Random Forest V2"

    best_metrics = random_forest_metrics

else:

    best_model = logistic_model

    best_name = "Logistic Regression V2"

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
# 14. SAVE V2 MODEL
# ============================================================

model_path = os.path.join(
    MODEL_DIR,
    "payment_likelihood_model_v2.joblib"
)


joblib.dump(
    best_model,
    model_path
)


print()
print(
    "V2 model saved to:"
)

print(
    model_path
)


# ============================================================
# 15. SAVE METRICS
# ============================================================

metrics_path = os.path.join(
    MODEL_DIR,
    "model_metrics_v2.json"
)


metrics_output = {

    "model_version":
        "V2",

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
    "V2 metrics saved to:"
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
    "test_predictions_v2.csv"
)


test_results.to_csv(
    predictions_path,
    index=False
)


print(
    "V2 test predictions saved to:"
)

print(
    predictions_path
)


# ============================================================
# 17. FEATURE IMPORTANCE
# ============================================================

print()
print("=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)


# Random Forest feature importance is available directly
# after preprocessing.

if best_name == "Random Forest V2":

    fitted_preprocessor = (
        best_model
        .named_steps[
            "preprocessor"
        ]
    )

    classifier = (
        best_model
        .named_steps[
            "classifier"
        ]
    )


    feature_names = (
        fitted_preprocessor
        .get_feature_names_out()
    )


    importances = (
        classifier
        .feature_importances_
    )


    importance_df = pd.DataFrame({

        "feature":
            feature_names,

        "importance":
            importances
    })


    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False
        )
    )


    print(
        importance_df.head(
            15
        ).to_string(
            index=False
        )
    )


    importance_path = os.path.join(
        MODEL_DIR,
        "feature_importance_v2.csv"
    )


    importance_df.to_csv(
        importance_path,
        index=False
    )


    print()
    print(
        "Feature importance saved to:"
    )

    print(
        importance_path
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("          MODEL V2 TRAINING COMPLETE")
print("=" * 70)
print()