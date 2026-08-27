# ============================================================
# COLLECTIQ
# END-TO-END AI COLLECTION AGENT
# ============================================================

import os
import json

import joblib
import numpy as np
import pandas as pd

from investigation.investigator import investigate
from investigation.policy_engine import evaluate_policy


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data"
MODEL_DIR = "model"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "payment_likelihood_model_v2.joblib"
)


# ============================================================
# STARTUP
# ============================================================

print()
print("=" * 70)
print("             COLLECTIQ AI AGENT")
print("=" * 70)


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("Loading payment likelihood model...")

model = joblib.load(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# LOAD DATASETS
# ============================================================

print()
print("Loading datasets...")

invoices = pd.read_csv(
    os.path.join(
        DATA_DIR,
        "invoices.csv"
    )
)

communications = pd.read_csv(
    os.path.join(
        DATA_DIR,
        "communications.csv"
    )
)

customers = pd.read_csv(
    os.path.join(
        DATA_DIR,
        "customers.csv"
    )
)

print(
    f"Invoices:        {len(invoices):,}"
)

print(
    f"Communications:  {len(communications):,}"
)

print(
    f"Customers:       {len(customers):,}"
)


# ============================================================
# FEATURE BUILDER
# ============================================================

def build_features(invoice):

    invoice_amount = float(
        invoice["invoice_amount"]
    )

    days_overdue = float(
        invoice["days_overdue"]
    )

    payment_terms_days = float(
        invoice["payment_terms_days"]
    )

    previous_invoice_count = int(
        invoice["previous_invoice_count"]
    )

    previous_paid_count = int(
        invoice["previous_paid_count"]
    )

    historical_paid_ratio = float(
        invoice["historical_paid_ratio"]
    )

    average_payment_delay = float(
        invoice["average_payment_delay"]
    )

    previous_dispute_count = int(
        invoice["previous_dispute_count"]
    )

    # --------------------------------------------------------
    # Derived features
    # --------------------------------------------------------

    log_invoice_amount = np.log1p(
        invoice_amount
    )

    if payment_terms_days > 0:

        delay_vs_terms_ratio = (
            days_overdue
            /
            payment_terms_days
        )

    else:

        delay_vs_terms_ratio = 0.0


    previous_unpaid_count = (
        previous_invoice_count
        -
        previous_paid_count
    )


    if previous_invoice_count > 0:

        dispute_pressure = (
            previous_dispute_count
            /
            previous_invoice_count
        )

    else:

        dispute_pressure = 0.0


    # Keep this feature bounded between 0 and 1.
    customer_history_score = (

        0.60
        * historical_paid_ratio

        -

        0.15
        * dispute_pressure

        -

        0.10
        * (
            average_payment_delay
            /
            30.0
        )
    )


    customer_history_score = max(
        0.0,
        min(
            1.0,
            customer_history_score
        )
    )


    # --------------------------------------------------------
    # EXACT V2 MODEL FEATURES
    # --------------------------------------------------------

    features = pd.DataFrame([{

        "invoice_amount":
            invoice_amount,

        "log_invoice_amount":
            log_invoice_amount,

        "days_overdue":
            days_overdue,

        "payment_terms_days":
            payment_terms_days,

        "delay_vs_terms_ratio":
            delay_vs_terms_ratio,

        "previous_invoice_count":
            previous_invoice_count,

        "previous_paid_count":
            previous_paid_count,

        "historical_paid_ratio":
            historical_paid_ratio,

        "previous_unpaid_count":
            previous_unpaid_count,

        "average_payment_delay":
            average_payment_delay,

        "previous_dispute_count":
            previous_dispute_count,

        "dispute_pressure":
            dispute_pressure,

        "customer_history_score":
            customer_history_score,

        "industry":
            invoice["industry"],

        "customer_type":
            invoice["customer_type"],

        "po_match":
            bool(invoice["po_match"])
    }])


    return features


# ============================================================
# GET COMMUNICATIONS FOR AN INVOICE
# ============================================================

def get_customer_communications(invoice_id):

    records = communications[
        communications["invoice_id"]
        ==
        invoice_id
    ]


    if records.empty:

        return []


    records = records.sort_values(
        "timestamp"
    )


    return records[
        "message"
    ].dropna().tolist()


# ============================================================
# SELECT DEMO INVOICES
# ============================================================

def find_demo_invoices():

    print()
    print("Selecting demo invoices...")


    # --------------------------------------------------------
    # Get overdue invoices
    # --------------------------------------------------------

    overdue = invoices[
        invoices["invoice_status"]
        ==
        "OVERDUE"
    ].copy()


    print(
        f"Overdue invoices available: "
        f"{len(overdue):,}"
    )


    if overdue.empty:

        return pd.DataFrame()


    selected_rows = []
    selected_ids = set()


    # --------------------------------------------------------
    # Helper function
    # --------------------------------------------------------

    def add_first_available(
        candidates
    ):

        if candidates.empty:

            return


        candidates = candidates[
            ~candidates["invoice_id"].isin(
                selected_ids
            )
        ]


        if candidates.empty:

            return


        row = candidates.iloc[0]


        selected_rows.append(
            row
        )


        selected_ids.add(
            row["invoice_id"]
        )


    # --------------------------------------------------------
    # CASE 1
    # Low-value / strong payment history
    # --------------------------------------------------------

    case_1 = overdue[
        overdue["invoice_amount"]
        <
        1_000_000
    ].sort_values(
        "historical_paid_ratio",
        ascending=False
    )


    add_first_available(
        case_1
    )


    # --------------------------------------------------------
    # CASE 2
    # PO mismatch
    # --------------------------------------------------------

    case_2 = overdue[
        overdue["po_match"]
        ==
        False
    ].sort_values(
        "days_overdue",
        ascending=False
    )


    add_first_available(
        case_2
    )


    # --------------------------------------------------------
    # CASE 3
    # Invoice with customer communication
    # --------------------------------------------------------

    communication_ids = set(
        communications[
            "invoice_id"
        ]
        .dropna()
        .unique()
    )


    case_3 = overdue[
        overdue["invoice_id"].isin(
            communication_ids
        )
    ].sort_values(
        "historical_paid_ratio",
        ascending=False
    )


    add_first_available(
        case_3
    )


    # --------------------------------------------------------
    # CASE 4
    # Long overdue / higher risk
    # --------------------------------------------------------

    case_4 = overdue[
        (
            overdue["days_overdue"]
            >=
            60
        )
        &
        (
            overdue["invoice_amount"]
            <
            1_000_000
        )
    ].sort_values(
        "days_overdue",
        ascending=False
    )


    add_first_available(
        case_4
    )


    # --------------------------------------------------------
    # CASE 5
    # High-value invoice
    # --------------------------------------------------------

    case_5 = overdue[
        overdue["invoice_amount"]
        >=
        1_000_000
    ].sort_values(
        "invoice_amount",
        ascending=False
    )


    add_first_available(
        case_5
    )


    print(
        f"Demo invoices selected: "
        f"{len(selected_rows)}"
    )


    if not selected_rows:

        return pd.DataFrame()


    return pd.DataFrame(
        selected_rows
    ).head(5)


# ============================================================
# PROCESS ONE INVOICE
# ============================================================

def process_invoice(invoice):

    invoice_id = invoice[
        "invoice_id"
    ]


    print()
    print("=" * 70)
    print(
        f"PROCESSING INVOICE: "
        f"{invoice_id}"
    )
    print("=" * 70)


    # --------------------------------------------------------
    # STEP 1 — BUILD FEATURES
    # --------------------------------------------------------

    features = build_features(
        invoice
    )


    # --------------------------------------------------------
    # STEP 2 — ML PREDICTION
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        features
    )[0]


    # Class 1 = Paid
    payment_probability = float(
        probabilities[1]
    )


    # --------------------------------------------------------
    # STEP 3 — EXPECTED RECOVERY
    # --------------------------------------------------------

    invoice_amount = float(
        invoice["invoice_amount"]
    )


    expected_recovery = (
        invoice_amount
        *
        payment_probability
    )


    # --------------------------------------------------------
    # STEP 4 — COMMUNICATION INVESTIGATION
    # --------------------------------------------------------

    messages = (
        get_customer_communications(
            invoice_id
        )
    )


    investigation = investigate(

        invoice.to_dict(),

        messages,

        payment_probability
    )


    # Add expected recovery.

    investigation[
        "expected_recovery"
    ] = round(
        expected_recovery,
        2
    )


    # --------------------------------------------------------
    # STEP 5 — POLICY ENGINE
    # --------------------------------------------------------

    policy = evaluate_policy(

        invoice.to_dict(),

        investigation
    )


    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    result = {

        "invoice_id":
            invoice_id,

        "customer_id":
            invoice["customer_id"],

        "invoice_amount":
            invoice_amount,

        "days_overdue":
            int(
                invoice["days_overdue"]
            ),

        "payment_probability":
            round(
                payment_probability,
                4
            ),

        "expected_recovery":
            round(
                expected_recovery,
                2
            ),

        "diagnosis":
            investigation[
                "diagnosis"
            ],

        "communication_signals":
            investigation[
                "communication_signals"
            ],

        "invoice_signals":
            investigation[
                "invoice_signals"
            ],

        "recommended_action":
            investigation[
                "recommended_action"
            ],

        "policy":
            policy
    }


    return result


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(result):

    print()
    print("=" * 70)
    print("              COLLECTIQ DECISION")
    print("=" * 70)


    print()
    print(
        f"Invoice:             "
        f"{result['invoice_id']}"
    )


    print(
        f"Customer:            "
        f"{result['customer_id']}"
    )


    print(
        f"Invoice amount:      "
        f"₹{result['invoice_amount']:,.2f}"
    )


    print(
        f"Days overdue:        "
        f"{result['days_overdue']}"
    )


    print()
    print(
        f"Payment likelihood:  "
        f"{result['payment_probability']:.1%}"
    )


    print(
        f"Expected recovery:   "
        f"₹{result['expected_recovery']:,.2f}"
    )


    print()
    print("DIAGNOSIS")
    print("-" * 70)


    diagnosis = result[
        "diagnosis"
    ]


    print(
        f"Type:       "
        f"{diagnosis['diagnosis']}"
    )


    print(
        f"Confidence: "
        f"{diagnosis['confidence']:.1%}"
    )


    print(
        f"Reason:     "
        f"{diagnosis['reason']}"
    )


    print()
    print("EVIDENCE")
    print("-" * 70)


    signals = result[
        "communication_signals"
    ]


    if signals:

        for signal in signals:

            print(
                f"- [{signal['type']}] "
                f"{signal['message']}"
            )

    else:

        print(
            "- No relevant communication signals found."
        )


    print()
    print("RECOMMENDED ACTION")
    print("-" * 70)


    action = result[
        "recommended_action"
    ]


    print(
        f"Action:   "
        f"{action['action']}"
    )


    print(
        f"Priority: "
        f"{action['priority']}"
    )


    print(
        f"Reason:   "
        f"{action['reason']}"
    )


    print()
    print("POLICY DECISION")
    print("-" * 70)


    policy = result[
        "policy"
    ]


    print(
        f"Decision: "
        f"{policy['decision']}"
    )


    print(
        f"Approved: "
        f"{policy['approved']}"
    )


    print(
        f"Final action: "
        f"{policy['final_action']}"
    )


    print(
        f"Reason: "
        f"{policy['reason']}"
    )


    if policy[
        "policy_flags"
    ]:

        print(
            "Flags:"
        )

        for flag in policy[
            "policy_flags"
        ]:

            print(
                f"  - {flag}"
            )


    print()
    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    demo_invoices = (
        find_demo_invoices()
    )


    if demo_invoices.empty:

        print()
        print(
            "ERROR: No overdue invoices "
            "were found."
        )

        raise SystemExit(1)


    print()
    print(
        "Running CollectIQ on "
        f"{len(demo_invoices)} "
        "demo invoices..."
    )


    results = []


    for _, invoice in (
        demo_invoices.iterrows()
    ):

        try:

            result = process_invoice(
                invoice
            )


            display_result(
                result
            )


            results.append(
                result
            )


        except Exception as error:

            print()
            print(
                "ERROR PROCESSING INVOICE:"
            )

            print(
                invoice["invoice_id"]
            )

            print(
                f"{type(error).__name__}: "
                f"{error}"
            )


    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output_path = os.path.join(
        MODEL_DIR,
        "collectiq_agent_results.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            default=str
        )


    print()
    print(
        "Agent results saved to:"
    )

    print(
        output_path
    )


    print()
    print("=" * 70)
    print("       COLLECTIQ AGENT COMPLETE")
    print("=" * 70)