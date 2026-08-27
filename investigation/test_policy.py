from investigator import investigate
from policy_engine import (
    evaluate_policy,
    policy_summary
)


def run_test(
    title,
    invoice,
    messages,
    payment_probability
):

    investigation = investigate(
        invoice,
        messages,
        payment_probability
    )

    policy = evaluate_policy(
        invoice,
        investigation
    )

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

    print()
    print("DIAGNOSIS:")
    print(
        investigation.get(
            "diagnosis",
            {}
        )
    )

    print()
    print("RECOMMENDED ACTION:")
    print(
        investigation.get(
            "recommended_action",
            {}
        )
    )

    print()
    print("POLICY RESULT:")
    print(policy)

    print()
    print(
        policy_summary(policy)
    )


# ============================================================
# TEST 1
# CLEAR PAYMENT DELAY
# Expected:
# AUTO-APPROVED → SEND_REMINDER
# ============================================================

invoice_1 = {

    "invoice_id":
        "INV_POLICY_001",

    "invoice_amount":
        200000,

    "days_overdue":
        12,

    "historical_paid_ratio":
        0.91,

    "previous_dispute_count":
        0,

    "po_match":
        True
}


messages_1 = [

    "The payment is delayed due to our "
    "internal payment processing timeline.",

    "Please send us a reminder next week."
]


run_test(

    "POLICY TEST 1 — NORMAL PAYMENT DELAY",

    invoice_1,

    messages_1,

    0.83
)


# ============================================================
# TEST 2
# HIGH-VALUE INVOICE
# Expected:
# HUMAN REVIEW
# ============================================================

invoice_2 = {

    "invoice_id":
        "INV_POLICY_002",

    "invoice_amount":
        1500000,

    "days_overdue":
        20,

    "historical_paid_ratio":
        0.90,

    "previous_dispute_count":
        0,

    "po_match":
        True
}


messages_2 = [

    "We will process the payment next week."
]


run_test(

    "POLICY TEST 2 — HIGH VALUE",

    invoice_2,

    messages_2,

    0.82
)


# ============================================================
# TEST 3
# PO MISMATCH
# Expected:
# AUTO-APPROVED → REQUEST_DOCUMENT_RECONCILIATION
# ============================================================

invoice_3 = {

    "invoice_id":
        "INV_POLICY_003",

    "invoice_amount":
        450000,

    "days_overdue":
        31,

    "historical_paid_ratio":
        0.82,

    "previous_dispute_count":
        1,

    "po_match":
        False
}


messages_3 = [

    "The invoice amount does not match "
    "the purchase order.",

    "Please verify the PO number before "
    "we process payment."
]


run_test(

    "POLICY TEST 3 — PO MISMATCH",

    invoice_3,

    messages_3,

    0.72
)


# ============================================================
# TEST 4
# LOW PAYMENT PROBABILITY
# Expected:
# HUMAN REVIEW
# ============================================================

invoice_4 = {

    "invoice_id":
        "INV_POLICY_004",

    "invoice_amount":
        400000,

    "days_overdue":
        75,

    "historical_paid_ratio":
        0.32,

    "previous_dispute_count":
        4,

    "po_match":
        True
}


messages_4 = [

    "We are currently unable to make "
    "the payment due to cash flow constraints.",

    "We need additional time to arrange funds."
]


run_test(

    "POLICY TEST 4 — LOW PAYMENT PROBABILITY",

    invoice_4,

    messages_4,

    0.21
)