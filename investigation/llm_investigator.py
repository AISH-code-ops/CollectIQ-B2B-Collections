import json
import os

from dotenv import load_dotenv
from openai import OpenAI


# ============================================================
# COLLECTIQ
# LLM INVESTIGATION ENGINE
# ============================================================

load_dotenv()


API_KEY = os.getenv(
    "OPENAI_API_KEY"
)


if not API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is not configured. "
        "Add it to your .env file."
    )


client = OpenAI(
    api_key=API_KEY
)


# ============================================================
# SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are CollectIQ, an AI investigation assistant for B2B
accounts receivable teams.

Your job is to investigate overdue invoices and determine the
most likely reason for delayed payment.

You must reason ONLY from the information provided.

Possible diagnoses:

- PAYMENT_DELAY
- CASH_FLOW_ISSUE
- PO_MISMATCH
- ADMINISTRATIVE_DELAY
- PROMISE_TO_PAY
- CUSTOMER_PAYMENT_RISK
- HIGH_COLLECTION_RISK
- UNKNOWN

Possible recommended actions:

- SEND_REMINDER
- SEND_PAYMENT_LINK
- TRACK_PROMISE
- REQUEST_DOCUMENT_RECONCILIATION
- REQUEST_INTERNAL_APPROVAL_UPDATE
- OFFER_PAYMENT_PLAN
- ESCALATE
- HUMAN_REVIEW

Important rules:

1. Never invent facts.
2. Never claim that a customer definitely will or will not pay.
3. Treat payment probability as a model estimate, not certainty.
4. Give evidence from the supplied invoice or communication data.
5. If evidence is insufficient, use UNKNOWN or HUMAN_REVIEW.
6. High-value or ambiguous cases should favor HUMAN_REVIEW.
7. The AI recommends an action; it does not execute the action.
8. Return ONLY valid JSON.

The JSON schema must contain:

{
    "diagnosis": "string",
    "confidence": number,
    "evidence": ["string"],
    "recommended_action": "string",
    "reason": "string",
    "urgency": "LOW | MEDIUM | HIGH",
    "needs_human_review": true
}
"""


# ============================================================
# INVESTIGATION FUNCTION
# ============================================================

def investigate_with_llm(
    invoice,
    messages,
    payment_probability
):

    invoice_context = {

        "invoice_id":
            invoice.get(
                "invoice_id"
            ),

        "invoice_amount":
            invoice.get(
                "invoice_amount"
            ),

        "days_overdue":
            invoice.get(
                "days_overdue"
            ),

        "payment_terms_days":
            invoice.get(
                "payment_terms_days"
            ),

        "industry":
            invoice.get(
                "industry"
            ),

        "customer_type":
            invoice.get(
                "customer_type"
            ),

        "historical_paid_ratio":
            invoice.get(
                "historical_paid_ratio"
            ),

        "previous_invoice_count":
            invoice.get(
                "previous_invoice_count"
            ),

        "previous_paid_count":
            invoice.get(
                "previous_paid_count"
            ),

        "average_payment_delay":
            invoice.get(
                "average_payment_delay"
            ),

        "previous_dispute_count":
            invoice.get(
                "previous_dispute_count"
            ),

        "po_match":
            invoice.get(
                "po_match"
            ),

        "payment_probability":
            round(
                float(
                    payment_probability
                ),
                4
            )
    }


    user_prompt = f"""
Investigate this overdue B2B invoice.

INVOICE DATA:
{json.dumps(invoice_context, indent=2)}

CUSTOMER COMMUNICATIONS:
{json.dumps(messages, indent=2)}

Determine:

1. The most likely reason for delayed payment.
2. The strongest evidence supporting that diagnosis.
3. The safest useful next action.
4. Whether human review is required.

Remember:
- Do not invent information.
- Payment probability is only a model estimate.
- The recommended action is a recommendation, not an executed action.
- Return only valid JSON.
"""


    response = client.chat.completions.create(

        model="gpt-5-mini",

        temperature=0,

        response_format={
            "type": "json_object"
        },

        messages=[

            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },

            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )


    content = response.choices[
        0
    ].message.content


    result = json.loads(
        content
    )


    return result