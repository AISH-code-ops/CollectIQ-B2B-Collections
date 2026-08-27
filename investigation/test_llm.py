from llm_investigator import investigate_with_llm


invoice = {

    "invoice_id":
        "INV_DEMO_001",

    "invoice_amount":
        780000,

    "days_overdue":
        31,

    "payment_terms_days":
        30,

    "industry":
        "Technology",

    "customer_type":
        "Enterprise",

    "historical_paid_ratio":
        0.82,

    "previous_invoice_count":
        20,

    "previous_paid_count":
        17,

    "average_payment_delay":
        7,

    "previous_dispute_count":
        1,

    "po_match":
        False
}


messages = [

    "The invoice amount does not match the purchase order.",

    "Please check the PO number before we process payment."
]


result = investigate_with_llm(

    invoice,

    messages,

    0.24
)


print()
print("=" * 70)
print("COLLECTIQ LLM INVESTIGATION")
print("=" * 70)

print()

print(
    "Diagnosis:"
)

print(
    result["diagnosis"]
)

print()

print(
    "Confidence:"
)

print(
    result["confidence"]
)

print()

print(
    "Evidence:"
)

for evidence in result["evidence"]:

    print(
        f"- {evidence}"
    )

print()

print(
    "Recommended action:"
)

print(
    result["recommended_action"]
)

print()

print(
    "Reason:"
)

print(
    result["reason"]
)

print()

print(
    "Urgency:"
)

print(
    result["urgency"]
)

print()

print(
    "Human review:"
)

print(
    result["needs_human_review"]
)