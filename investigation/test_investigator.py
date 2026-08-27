from investigator import investigate


# ============================================================
# TEST CASE 1
# PO MISMATCH
# ============================================================

invoice_1 = {

    "invoice_id": "INV_DEMO_001",

    "invoice_amount": 780000,

    "days_overdue": 31,

    "historical_paid_ratio": 0.82,

    "previous_dispute_count": 1,

    "po_match": False
}


messages_1 = [

    "The invoice amount does not match the purchase order.",

    "Please check the PO number before we process payment."
]


result_1 = investigate(
    invoice_1,
    messages_1,
    0.24
)


print()
print("=" * 70)
print("TEST CASE 1 — PO MISMATCH")
print("=" * 70)

print(result_1)


# ============================================================
# TEST CASE 2
# CASH FLOW
# ============================================================

invoice_2 = {

    "invoice_id": "INV_DEMO_002",

    "invoice_amount": 450000,

    "days_overdue": 38,

    "historical_paid_ratio": 0.62,

    "previous_dispute_count": 0,

    "po_match": True
}


messages_2 = [

    "We are currently facing a cash flow issue.",

    "Can we get some additional time to complete this payment?"
]


result_2 = investigate(
    invoice_2,
    messages_2,
    0.48
)


print()
print("=" * 70)
print("TEST CASE 2 — CASH FLOW")
print("=" * 70)

print(result_2)


# ============================================================
# TEST CASE 3
# PROMISE TO PAY
# ============================================================

invoice_3 = {

    "invoice_id": "INV_DEMO_003",

    "invoice_amount": 200000,

    "days_overdue": 12,

    "historical_paid_ratio": 0.91,

    "previous_dispute_count": 0,

    "po_match": True
}


messages_3 = [

    "We will make the payment by Friday."
]


result_3 = investigate(
    invoice_3,
    messages_3,
    0.83
)


print()
print("=" * 70)
print("TEST CASE 3 — PROMISE TO PAY")
print("=" * 70)

print(result_3)