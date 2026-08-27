import re


# ============================================================
# COLLECTIQ
# AI INVESTIGATION ENGINE
# ============================================================


# ============================================================
# KEYWORD GROUPS
# ============================================================

PO_MISMATCH_TERMS = [
    "purchase order",
    "purchase-order",
    "po number",
    "po amount",
    "po mismatch",
    "purchase order mismatch",
    "does not match the po",
    "does not match the purchase order",
    "invoice does not match",
    "invoice amount does not match",
    "incorrect po",
    "wrong po"
]


CASH_FLOW_TERMS = [
    "cash flow",
    "cashflow",
    "incoming funds",
    "liquidity",
    "funds",
    "financial difficulty",
    "additional time"
]


ADMIN_TERMS = [
    "approval",
    "internal approval",
    "accounts team",
    "finance department",
    "verification",
    "processing"
]


PAYMENT_DELAY_TERMS = [
    "processing",
    "pending",
    "payment soon",
    "payment is being processed",
    "will process"
]


PROMISE_TERMS = [
    "will make the payment",
    "payment next week",
    "clear the outstanding",
    "by friday",
    "by monday",
    "end of the week"
]


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if text is None:
        return ""

    text = str(text).lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# KEYWORD DETECTION
# ============================================================

def contains_any(
    text,
    keywords
):

    text = normalize_text(
        text
    )

    for keyword in keywords:

        keyword = normalize_text(
            keyword
        )

        # Exact word/phrase matching instead of
        # substring matching.
        pattern = (
            r"\b"
            + re.escape(keyword)
            + r"\b"
        )

        if re.search(
            pattern,
            text
        ):
            return True

    return False

# ============================================================
# COMMUNICATION SIGNAL EXTRACTION
# ============================================================

def analyze_communications(
    messages
):

    signals = []

    for message in messages:

        text = normalize_text(
            message
        )

        if not text:
            continue


        if contains_any(
            text,
            PO_MISMATCH_TERMS
        ):

            signals.append({
                "type": "PO_MISMATCH",
                "message": message
            })


        elif contains_any(
            text,
            CASH_FLOW_TERMS
        ):

            signals.append({
                "type": "CASH_FLOW_ISSUE",
                "message": message
            })


        elif contains_any(
            text,
            ADMIN_TERMS
        ):

            signals.append({
                "type": "ADMINISTRATIVE_DELAY",
                "message": message
            })


        elif contains_any(
            text,
            PROMISE_TERMS
        ):

            signals.append({
                "type": "PROMISE_TO_PAY",
                "message": message
            })


        elif contains_any(
            text,
            PAYMENT_DELAY_TERMS
        ):

            signals.append({
                "type": "PAYMENT_DELAY",
                "message": message
            })


    return signals


# ============================================================
# INVOICE RISK SIGNALS
# ============================================================

def analyze_invoice(
    invoice
):

    signals = []


    days_overdue = float(
        invoice.get(
            "days_overdue",
            0
        )
    )


    historical_paid_ratio = float(
        invoice.get(
            "historical_paid_ratio",
            0.5
        )
    )


    previous_disputes = int(
        invoice.get(
            "previous_dispute_count",
            0
        )
    )


    po_match = invoice.get(
        "po_match",
        True
    )


    if days_overdue >= 60:

        signals.append({
            "type": "SEVERE_OVERDUE",
            "value": days_overdue
        })

    elif days_overdue >= 30:

        signals.append({
            "type": "SIGNIFICANT_OVERDUE",
            "value": days_overdue
        })

    elif days_overdue > 0:

        signals.append({
            "type": "RECENTLY_OVERDUE",
            "value": days_overdue
        })


    if historical_paid_ratio < 0.50:

        signals.append({
            "type": "WEAK_PAYMENT_HISTORY",
            "value": historical_paid_ratio
        })

    elif historical_paid_ratio >= 0.80:

        signals.append({
            "type": "STRONG_PAYMENT_HISTORY",
            "value": historical_paid_ratio
        })


    if previous_disputes >= 3:

        signals.append({
            "type": "REPEATED_DISPUTES",
            "value": previous_disputes
        })


    if not po_match:

        signals.append({
            "type": "PO_MISMATCH"
        })


    return signals


# ============================================================
# RULE-BASED DIAGNOSIS
#
# This is our fallback investigation engine.
#
# Later, the LLM will perform richer reasoning using the same
# structured evidence.
# ============================================================

def diagnose(
    invoice,
    communication_signals
):

    invoice_signals = analyze_invoice(
        invoice
    )


    communication_types = [
        signal["type"]
        for signal in communication_signals
    ]


    invoice_types = [
        signal["type"]
        for signal in invoice_signals
    ]


    all_types = (
        communication_types
        + invoice_types
    )


    # --------------------------------------------------------
    # Priority 1: PO mismatch
    # --------------------------------------------------------

    if "PO_MISMATCH" in all_types:

        return {
            "diagnosis": "PO_MISMATCH",
            "confidence": 0.91,
            "reason": (
                "The invoice or customer communication "
                "indicates a purchase-order mismatch."
            )
        }


    # --------------------------------------------------------
    # Priority 2: Cash-flow problem
    # --------------------------------------------------------

    if "CASH_FLOW_ISSUE" in communication_types:

        return {
            "diagnosis": "CASH_FLOW_ISSUE",
            "confidence": 0.88,
            "reason": (
                "Customer communication indicates "
                "a cash-flow or funding constraint."
            )
        }


    # --------------------------------------------------------
    # Priority 3: Administrative delay
    # --------------------------------------------------------

    if "ADMINISTRATIVE_DELAY" in communication_types:

        return {
            "diagnosis": "ADMINISTRATIVE_DELAY",
            "confidence": 0.86,
            "reason": (
                "Customer communication indicates "
                "internal approval or processing delay."
            )
        }


    # --------------------------------------------------------
    # Priority 4: Promise to pay
    # --------------------------------------------------------

    if "PROMISE_TO_PAY" in communication_types:

        return {
            "diagnosis": "PROMISE_TO_PAY",
            "confidence": 0.90,
            "reason": (
                "Customer communication contains "
                "a commitment to make payment."
            )
        }


    # --------------------------------------------------------
    # Priority 5: Severe overdue
    # --------------------------------------------------------

    if "SEVERE_OVERDUE" in invoice_types:

        return {
            "diagnosis": "HIGH_COLLECTION_RISK",
            "confidence": 0.78,
            "reason": (
                "The invoice has remained overdue "
                "for an extended period."
            )
        }


    # --------------------------------------------------------
    # Priority 6: Weak history
    # --------------------------------------------------------

    if "WEAK_PAYMENT_HISTORY" in invoice_types:

        return {
            "diagnosis": "CUSTOMER_PAYMENT_RISK",
            "confidence": 0.76,
            "reason": (
                "Historical payment behavior indicates "
                "an elevated collection risk."
            )
        }


    # --------------------------------------------------------
    # Default
    # --------------------------------------------------------

    return {
        "diagnosis": "PAYMENT_DELAY",
        "confidence": 0.62,
        "reason": (
            "The invoice is overdue but available evidence "
            "does not identify a specific operational cause."
        )
    }


# ============================================================
# ACTION RECOMMENDATION
# ============================================================

def recommend_action(
    invoice,
    diagnosis,
    payment_probability
):

    amount = float(
        invoice.get(
            "invoice_amount",
            0
        )
    )


    days_overdue = int(
        invoice.get(
            "days_overdue",
            0
        )
    )


    diagnosis_type = diagnosis[
        "diagnosis"
    ]


    # --------------------------------------------------------
    # PO mismatch
    # --------------------------------------------------------

    if diagnosis_type == "PO_MISMATCH":

        return {
            "action": "REQUEST_DOCUMENT_RECONCILIATION",
            "priority": "HIGH",
            "reason": (
                "Resolve the PO/invoice mismatch "
                "before requesting payment."
            )
        }


    # --------------------------------------------------------
    # Promise
    # --------------------------------------------------------

    if diagnosis_type == "PROMISE_TO_PAY":

        return {
            "action": "TRACK_PROMISE",
            "priority": "MEDIUM",
            "reason": (
                "Track the promised payment date "
                "and verify fulfillment."
            )
        }


    # --------------------------------------------------------
    # Cash flow
    # --------------------------------------------------------

    if diagnosis_type == "CASH_FLOW_ISSUE":

        return {
            "action": "OFFER_PAYMENT_PLAN",
            "priority": "HIGH",
            "reason": (
                "Customer indicates a cash-flow constraint; "
                "a structured payment option may improve recovery."
            )
        }


    # --------------------------------------------------------
    # Administrative delay
    # --------------------------------------------------------

    if diagnosis_type == "ADMINISTRATIVE_DELAY":

        return {
            "action": "REQUEST_INTERNAL_APPROVAL_UPDATE",
            "priority": "MEDIUM",
            "reason": (
                "Follow up on the customer's internal "
                "approval process."
            )
        }


    # --------------------------------------------------------
    # High-risk overdue
    # --------------------------------------------------------

    if (
        payment_probability < 0.30
        or days_overdue >= 60
    ):

        return {
            "action": "ESCALATE",
            "priority": "HIGH",
            "reason": (
                "Low payment likelihood or prolonged "
                "overdue status warrants escalation."
            )
        }


    # --------------------------------------------------------
    # Medium probability
    # --------------------------------------------------------

    if payment_probability < 0.60:

        return {
            "action": "SEND_PAYMENT_LINK",
            "priority": "MEDIUM",
            "reason": (
                "Moderate payment likelihood suggests "
                "a direct payment facilitation step."
            )
        }


    # --------------------------------------------------------
    # High probability
    # --------------------------------------------------------

    return {
        "action": "SEND_REMINDER",
        "priority": "LOW",
        "reason": (
            "Customer has a reasonable payment likelihood; "
            "a lightweight reminder is appropriate."
        )
    }


# ============================================================
# EXPECTED RECOVERY
# ============================================================

def calculate_expected_recovery(
    invoice_amount,
    payment_probability
):

    return round(
        float(invoice_amount)
        * float(payment_probability),
        2
    )


# ============================================================
# COMPLETE INVESTIGATION
# ============================================================

def investigate(
    invoice,
    messages,
    payment_probability
):

    communication_signals = (
        analyze_communications(
            messages
        )
    )


    diagnosis = diagnose(
        invoice,
        communication_signals
    )


    action = recommend_action(
        invoice,
        diagnosis,
        payment_probability
    )


    expected_recovery = (
        calculate_expected_recovery(
            invoice[
                "invoice_amount"
            ],
            payment_probability
        )
    )


    return {

        "invoice_id":
            invoice[
                "invoice_id"
            ],

        "payment_probability":
            round(
                float(
                    payment_probability
                ),
                4
            ),

        "expected_recovery":
            expected_recovery,

        "diagnosis":
            diagnosis,

        "communication_signals":
            communication_signals,

        "invoice_signals":
            analyze_invoice(
                invoice
            ),

        "recommended_action":
            action
    }