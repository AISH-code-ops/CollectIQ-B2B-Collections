# ============================================================
# COLLECTIQ END-TO-END EVALUATION
# ============================================================

import json
import os

import joblib
import numpy as np
import pandas as pd

from investigation.investigator import investigate
from investigation.policy_engine import evaluate_policy


# ============================================================
# PATHS
# ============================================================

DATA_DIR = "data"
MODEL_DIR = "model"

INVOICE_FILE = os.path.join(
    DATA_DIR,
    "invoices.csv"
)

COMMUNICATION_FILE = os.path.join(
    DATA_DIR,
    "communications.csv"
)

MODEL_FILE = os.path.join(
    MODEL_DIR,
    "payment_likelihood_model_v2.joblib"
)

CSV_FILE = os.path.join(
    MODEL_DIR,
    "collectiq_evaluation_results.csv"
)

JSON_FILE = os.path.join(
    MODEL_DIR,
    "collectiq_evaluation_results.json"
)


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 70)
print("          COLLECTIQ END-TO-END EVALUATION")
print("=" * 70)
print()


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading payment likelihood model...")

model = joblib.load(
    MODEL_FILE
)

print("Model loaded successfully.")


# ============================================================
# LOAD DATA
# ============================================================

print()
print("Loading datasets...")

invoices = pd.read_csv(
    INVOICE_FILE
)

communications = pd.read_csv(
    COMMUNICATION_FILE
)

print(
    f"Invoices:        {len(invoices):,}"
)

print(
    f"Communications:  {len(communications):,}"
)


# ============================================================
# OVERDUE INVOICES
# ============================================================

overdue = invoices[
    invoices["invoice_status"]
    ==
    "OVERDUE"
].copy()


print(
    f"Overdue invoices: {len(overdue):,}"
)

print()


# ============================================================
# BUILD MODEL FEATURES
# ============================================================

overdue[
    "log_invoice_amount"
] = np.log1p(
    overdue["invoice_amount"]
)


overdue[
    "delay_vs_terms_ratio"
] = (
    overdue["days_overdue"]
    /
    overdue["payment_terms_days"].replace(
        0,
        1
    )
)


overdue[
    "previous_unpaid_count"
] = (
    overdue["previous_invoice_count"]
    -
    overdue["previous_paid_count"]
)


overdue[
    "dispute_pressure"
] = (
    overdue["previous_dispute_count"]
    /
    overdue["previous_invoice_count"].replace(
        0,
        1
    )
)


# Keep this consistent with the feature builder used by
# the working CollectIQ agent.

overdue[
    "customer_history_score"
] = (

    0.60
    *
    overdue["historical_paid_ratio"]

    -

    0.15
    *
    overdue["dispute_pressure"]

    -

    0.10
    *
    (
        overdue["average_payment_delay"]
        /
        30.0
    )
)


overdue[
    "customer_history_score"
] = overdue[
    "customer_history_score"
].clip(
    0,
    1
)


# ============================================================
# MODEL FEATURES
# ============================================================

FEATURES = [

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

    "customer_history_score",

    "industry",

    "customer_type",

    "po_match"
]


# ============================================================
# CHECK FEATURES
# ============================================================

missing_features = [
    feature
    for feature in FEATURES
    if feature not in overdue.columns
]


if missing_features:

    print(
        "ERROR: Missing model features:"
    )

    for feature in missing_features:

        print(
            f"  - {feature}"
        )

    raise SystemExit(1)


# ============================================================
# PREDICT PAYMENT PROBABILITY
# ============================================================

print(
    "Generating payment predictions..."
)

overdue[
    "payment_probability"
] = model.predict_proba(
    overdue[FEATURES]
)[:, 1]


print(
    "Predictions generated."
)

print()


# ============================================================
# EVALUATION RESULTS
# ============================================================

results = []


total = len(
    overdue
)


print(
    f"Running CollectIQ on "
    f"{total:,} overdue invoices..."
)

print()


# ============================================================
# PROCESS EACH INVOICE
# ============================================================

for index, (_, row) in enumerate(
    overdue.iterrows(),
    start=1
):

    invoice = row.to_dict()

    invoice_id = invoice[
        "invoice_id"
    ]


    payment_probability = float(
        invoice[
            "payment_probability"
        ]
    )


    # --------------------------------------------------------
    # GET COMMUNICATIONS
    # --------------------------------------------------------

    invoice_messages = communications[
        communications["invoice_id"]
        ==
        invoice_id
    ]


    messages = (
        invoice_messages[
            "message"
        ]
        .dropna()
        .tolist()
    )


    # --------------------------------------------------------
    # INVESTIGATION
    # --------------------------------------------------------
    #
    # This matches the exact interface already used by
    # collectiq_agent.py.
    # --------------------------------------------------------

    try:

        investigation = investigate(

            invoice,

            messages,

            payment_probability
        )


    except Exception as error:

        investigation = {

            "diagnosis": {

                "diagnosis":
                    "INVESTIGATION_ERROR",

                "confidence":
                    0.0,

                "reason":
                    str(error)
            },

            "communication_signals":
                [],

            "invoice_signals":
                [],

            "recommended_action": {

                "action":
                    "HUMAN_REVIEW",

                "priority":
                    "HIGH",

                "reason":
                    "Investigation failed."
            },

            "payment_probability":
                payment_probability
        }


    # --------------------------------------------------------
    # Ensure probability exists
    # --------------------------------------------------------

    investigation[
        "payment_probability"
    ] = payment_probability


    # --------------------------------------------------------
    # EXPECTED RECOVERY
    # --------------------------------------------------------

    invoice_amount = float(
        invoice[
            "invoice_amount"
        ]
    )


    expected_recovery = (
        invoice_amount
        *
        payment_probability
    )


    investigation[
        "expected_recovery"
    ] = expected_recovery


    # --------------------------------------------------------
    # POLICY
    # --------------------------------------------------------

    try:

        policy = evaluate_policy(

            invoice,

            investigation
        )


    except Exception as error:

        policy = {

            "decision":
                "HUMAN_REVIEW",

            "approved":
                False,

            "final_action":
                "HUMAN_REVIEW",

            "reason":
                f"Policy evaluation failed: {error}",

            "policy_flags": [
                "POLICY_ERROR"
            ]
        }


    # --------------------------------------------------------
    # DIAGNOSIS
    # --------------------------------------------------------

    diagnosis = investigation.get(
        "diagnosis",
        {}
    )


    if not isinstance(
        diagnosis,
        dict
    ):

        diagnosis = {}


    diagnosis_type = diagnosis.get(
        "diagnosis",
        "UNKNOWN"
    )


    diagnosis_confidence = float(
        diagnosis.get(
            "confidence",
            0
        )
    )


    # --------------------------------------------------------
    # RECOMMENDED ACTION
    # --------------------------------------------------------

    recommended_action_data = (
        investigation.get(
            "recommended_action",
            {}
        )
    )


    if not isinstance(
        recommended_action_data,
        dict
    ):

        recommended_action_data = {}


    recommended_action = (
        recommended_action_data.get(
            "action",
            "HUMAN_REVIEW"
        )
    )


    # --------------------------------------------------------
    # POLICY RESULT
    # --------------------------------------------------------

    decision = policy.get(
        "decision",
        "HUMAN_REVIEW"
    )


    approved = bool(
        policy.get(
            "approved",
            False
        )
    )


    final_action = policy.get(
        "final_action",
        "HUMAN_REVIEW"
    )


    policy_flags = policy.get(
        "policy_flags",
        []
    )


    # --------------------------------------------------------
    # STORE RESULT
    # --------------------------------------------------------

    results.append({

        "invoice_id":
            invoice_id,

        "customer_id":
            invoice[
                "customer_id"
            ],

        "invoice_amount":
            invoice_amount,

        "days_overdue":
            int(
                invoice[
                    "days_overdue"
                ]
            ),

        "payment_probability":
            payment_probability,

        "expected_recovery":
            expected_recovery,

        "diagnosis":
            diagnosis_type,

        "diagnosis_confidence":
            diagnosis_confidence,

        "recommended_action":
            recommended_action,

        "policy_decision":
            decision,

        "approved":
            approved,

        "final_action":
            final_action,

        "policy_flags":
            "|".join(
                policy_flags
            )
    })


    # --------------------------------------------------------
    # PROGRESS
    # --------------------------------------------------------

    if (
        index % 500 == 0
        or
        index == total
    ):

        print(
            f"Processed "
            f"{index:,}/{total:,}"
        )


# ============================================================
# DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


# ============================================================
# BASIC COUNTS
# ============================================================

total_invoices = len(
    results_df
)


auto_approved = results_df[
    results_df["approved"]
    ==
    True
]


human_review = results_df[
    results_df["approved"]
    ==
    False
]


auto_count = len(
    auto_approved
)


human_count = len(
    human_review
)


if total_invoices > 0:

    auto_rate = (
        auto_count
        /
        total_invoices
        *
        100
    )

    human_rate = (
        human_count
        /
        total_invoices
        *
        100
    )

else:

    auto_rate = 0

    human_rate = 0


# ============================================================
# REVENUE
# ============================================================

total_at_risk = results_df[
    "invoice_amount"
].sum()


expected_recovery = results_df[
    "expected_recovery"
].sum()


auto_value = auto_approved[
    "invoice_amount"
].sum()


human_value = human_review[
    "invoice_amount"
].sum()


auto_expected_recovery = (
    auto_approved[
        "expected_recovery"
    ].sum()
)


human_expected_recovery = (
    human_review[
        "expected_recovery"
    ].sum()
)


if total_at_risk > 0:

    expected_recovery_rate = (
        expected_recovery
        /
        total_at_risk
        *
        100
    )

else:

    expected_recovery_rate = 0


# ============================================================
# DISTRIBUTIONS
# ============================================================

action_distribution = (
    results_df[
        "recommended_action"
    ]
    .value_counts()
    .to_dict()
)


final_action_distribution = (
    results_df[
        "final_action"
    ]
    .value_counts()
    .to_dict()
)


diagnosis_distribution = (
    results_df[
        "diagnosis"
    ]
    .value_counts()
    .to_dict()
)


# ============================================================
# POLICY FLAGS
# ============================================================

policy_flags = {}


for flags_string in results_df[
    "policy_flags"
]:

    if not flags_string:

        continue


    for flag in flags_string.split(
        "|"
    ):

        if not flag:

            continue


        policy_flags[
            flag
        ] = (
            policy_flags.get(
                flag,
                0
            )
            +
            1
        )


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("              COLLECTIQ EVALUATION RESULTS")
print("=" * 70)


print()
print("DATASET")
print("-" * 70)

print(
    f"Overdue invoices:        "
    f"{total_invoices:,}"
)


print()
print("AUTONOMY")
print("-" * 70)

print(
    f"Auto-approved cases:     "
    f"{auto_count:,}"
)

print(
    f"Human-review cases:      "
    f"{human_count:,}"
)

print(
    f"Auto-approval rate:      "
    f"{auto_rate:.2f}%"
)

print(
    f"Human-review rate:       "
    f"{human_rate:.2f}%"
)


print()
print("REVENUE")
print("-" * 70)

print(
    f"Revenue at risk:         "
    f"₹{total_at_risk:,.2f}"
)

print(
    f"Expected recovery:       "
    f"₹{expected_recovery:,.2f}"
)

print(
    f"Expected recovery rate:  "
    f"{expected_recovery_rate:.2f}%"
)

print(
    f"Value auto-approved:     "
    f"₹{auto_value:,.2f}"
)

print(
    f"Value human-reviewed:    "
    f"₹{human_value:,.2f}"
)


print()
print("EXPECTED RECOVERY BY ROUTE")
print("-" * 70)

print(
    f"Auto-approved recovery:  "
    f"₹{auto_expected_recovery:,.2f}"
)

print(
    f"Human-review recovery:   "
    f"₹{human_expected_recovery:,.2f}"
)


print()
print("RECOMMENDED ACTIONS")
print("-" * 70)

for action, count in sorted(
    action_distribution.items(),
    key=lambda item: item[1],
    reverse=True
):

    percentage = (
        count
        /
        total_invoices
        *
        100
    )

    print(
        f"{action:<35}"
        f"{count:>6,} "
        f"({percentage:>6.2f}%)"
    )


print()
print("FINAL POLICY ACTIONS")
print("-" * 70)

for action, count in sorted(
    final_action_distribution.items(),
    key=lambda item: item[1],
    reverse=True
):

    percentage = (
        count
        /
        total_invoices
        *
        100
    )

    print(
        f"{action:<35}"
        f"{count:>6,} "
        f"({percentage:>6.2f}%)"
    )


print()
print("DIAGNOSES")
print("-" * 70)

for diagnosis, count in sorted(
    diagnosis_distribution.items(),
    key=lambda item: item[1],
    reverse=True
):

    percentage = (
        count
        /
        total_invoices
        *
        100
    )

    print(
        f"{diagnosis:<35}"
        f"{count:>6,} "
        f"({percentage:>6.2f}%)"
    )


print()
print("POLICY FLAGS")
print("-" * 70)

if policy_flags:

    for flag, count in sorted(
        policy_flags.items(),
        key=lambda item: item[1],
        reverse=True
    ):

        print(
            f"{flag:<35}"
            f"{count:>6,}"
        )

else:

    print(
        "No policy flags."
    )


# ============================================================
# SAVE CSV
# ============================================================

results_df.to_csv(
    CSV_FILE,
    index=False
)


# ============================================================
# SAVE JSON
# ============================================================

summary = {

    "dataset": {

        "overdue_invoices":
            int(
                total_invoices
            )
    },

    "autonomy": {

        "auto_approved":
            int(
                auto_count
            ),

        "human_review":
            int(
                human_count
            ),

        "auto_approval_rate":
            round(
                float(
                    auto_rate
                ),
                2
            ),

        "human_review_rate":
            round(
                float(
                    human_rate
                ),
                2
            )
    },

    "revenue": {

        "revenue_at_risk":
            round(
                float(
                    total_at_risk
                ),
                2
            ),

        "expected_recovery":
            round(
                float(
                    expected_recovery
                ),
                2
            ),

        "expected_recovery_rate":
            round(
                float(
                    expected_recovery_rate
                ),
                2
            ),

        "value_auto_approved":
            round(
                float(
                    auto_value
                ),
                2
            ),

        "value_human_review":
            round(
                float(
                    human_value
                ),
                2
            ),

        "expected_auto_recovery":
            round(
                float(
                    auto_expected_recovery
                ),
                2
            ),

        "expected_human_recovery":
            round(
                float(
                    human_expected_recovery
                ),
                2
            )
    },

    "recommended_actions":
        action_distribution,

    "final_actions":
        final_action_distribution,

    "diagnoses":
        diagnosis_distribution,

    "policy_flags":
        policy_flags
}


with open(
    JSON_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 70)
print("EVALUATION FILES")
print("=" * 70)

print(
    f"CSV:  {CSV_FILE}"
)

print(
    f"JSON: {JSON_FILE}"
)

print()
print("=" * 70)
print("       COLLECTIQ EVALUATION COMPLETE")
print("=" * 70)