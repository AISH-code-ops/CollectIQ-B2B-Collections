# ============================================================
# COLLECTIQ POLICY ENGINE
# ============================================================
#
# The Policy Engine is the safety/guardrail layer of CollectIQ.
#
# Architecture:
#
# ML MODEL
#    ↓
# Payment probability
#    ↓
# INVESTIGATOR
#    ↓
# Diagnosis + recommended action
#    ↓
# POLICY ENGINE
#    ↓
# ┌───────────────────────┐
# │ AUTO APPROVE           │
# │ or                     │
# │ HUMAN REVIEW           │
# └───────────────────────┘
#
# The AI is NEVER allowed to freely execute risky actions.
# ============================================================


# ============================================================
# POLICY CONFIGURATION
# ============================================================

# Any invoice equal to or above this amount requires
# human approval.
HIGH_VALUE_THRESHOLD = 1_000_000


# Payment probability below this value is considered low.
LOW_PAYMENT_PROBABILITY = 0.40


# Diagnosis confidence below this value is considered
# insufficient for autonomous decision-making.
LOW_DIAGNOSIS_CONFIDENCE = 0.75


# ============================================================
# SAFE ADMINISTRATIVE ACTIONS
# ============================================================
#
# These actions do not directly commit money or significantly
# change the customer relationship.
#
# Therefore, they MAY be automatically approved if all other
# policy checks pass.
# ============================================================

SAFE_ADMINISTRATIVE_ACTIONS = {

    "REQUEST_DOCUMENT_RECONCILIATION",

    "REQUEST_INTERNAL_APPROVAL_UPDATE",

    "SEND_REMINDER",

    "SEND_PAYMENT_LINK",

    "TRACK_PROMISE"
}


# ============================================================
# HIGH-RISK ACTIONS
# ============================================================
#
# These actions can materially affect the customer relationship
# or financial outcome.
#
# They ALWAYS require human approval.
# ============================================================

HIGH_RISK_ACTIONS = {

    "ESCALATE",

    "OFFER_PAYMENT_PLAN",

    "NEGOTIATE_PAYMENT",

    "WRITE_OFF",

    "CLOSE_ACCOUNT",

    "CHANGE_CREDIT_TERMS"
}


# ============================================================
# HELPER FUNCTION
# ============================================================

def _get_value(data, key, default=None):

    """
    Safely retrieve a value from a dictionary.
    """

    if not isinstance(data, dict):
        return default

    return data.get(key, default)


# ============================================================
# NORMALIZE INVESTIGATION RESULT
# ============================================================

def _extract_investigation_values(investigation):

    """
    Extract the important values from the investigation result.

    Supports the structure currently produced by CollectIQ:

    {
        "payment_probability": 0.43,

        "diagnosis": {
            "diagnosis": "...",
            "confidence": 0.86,
            "reason": "..."
        },

        "recommended_action": {
            "action": "...",
            "priority": "...",
            "reason": "..."
        }
    }
    """

    if not isinstance(investigation, dict):

        return {
            "payment_probability": 0.0,
            "diagnosis_confidence": 0.0,
            "action": "HUMAN_REVIEW"
        }


    # --------------------------------------------------------
    # Payment probability
    # --------------------------------------------------------

    payment_probability = _get_value(
        investigation,
        "payment_probability",
        None
    )


    # Sometimes payment probability may be stored as
    # "payment_likelihood".

    if payment_probability is None:

        payment_probability = _get_value(
            investigation,
            "payment_likelihood",
            0
        )


    try:

        payment_probability = float(
            payment_probability
        )

    except (
        TypeError,
        ValueError
    ):

        payment_probability = 0.0


    # --------------------------------------------------------
    # Diagnosis
    # --------------------------------------------------------

    diagnosis = _get_value(
        investigation,
        "diagnosis",
        {}
    )


    if not isinstance(
        diagnosis,
        dict
    ):

        diagnosis = {}


    diagnosis_confidence = _get_value(
        diagnosis,
        "confidence",
        0
    )


    try:

        diagnosis_confidence = float(
            diagnosis_confidence
        )

    except (
        TypeError,
        ValueError
    ):

        diagnosis_confidence = 0.0


    # --------------------------------------------------------
    # Recommended action
    # --------------------------------------------------------

    recommended_action = _get_value(
        investigation,
        "recommended_action",
        {}
    )


    if not isinstance(
        recommended_action,
        dict
    ):

        recommended_action = {}


    action = _get_value(
        recommended_action,
        "action",
        "HUMAN_REVIEW"
    )


    return {

        "payment_probability":
            payment_probability,

        "diagnosis_confidence":
            diagnosis_confidence,

        "action":
            action
    }


# ============================================================
# MAIN POLICY FUNCTION
# ============================================================

def evaluate_policy(
    invoice,
    investigation
):

    """
    Evaluate an AI recommendation against CollectIQ's
    safety policies.

    Parameters
    ----------
    invoice : dict
        Invoice information.

    investigation : dict
        Result produced by the investigation/AI layer.

    Returns
    -------
    dict
        Policy decision.
    """


    # ========================================================
    # EXTRACT INVOICE AMOUNT
    # ========================================================

    invoice_amount = _get_value(
        invoice,
        "invoice_amount",
        0
    )


    try:

        invoice_amount = float(
            invoice_amount
        )

    except (
        TypeError,
        ValueError
    ):

        invoice_amount = 0.0


    # ========================================================
    # EXTRACT INVESTIGATION VALUES
    # ========================================================

    values = _extract_investigation_values(
        investigation
    )


    payment_probability = values[
        "payment_probability"
    ]


    diagnosis_confidence = values[
        "diagnosis_confidence"
    ]


    action = values[
        "action"
    ]


    # ========================================================
    # POLICY CHECK 1
    # MISSING / INVALID INVESTIGATION
    # ========================================================

    if not isinstance(
        investigation,
        dict
    ):

        return {

            "decision":
                "HUMAN_REVIEW",

            "approved":
                False,

            "final_action":
                "HUMAN_REVIEW",

            "reason":
                "The investigation result is missing "
                "or invalid.",

            "policy_flags": [
                "INVALID_INVESTIGATION"
            ]
        }


    # ========================================================
    # POLICY CHECK 2
    # LOW DIAGNOSIS CONFIDENCE
    # ========================================================
    #
    # If the AI isn't confident enough about WHY the customer
    # has not paid, we do not allow autonomous action.
    # ========================================================

    if (
        diagnosis_confidence
        <
        LOW_DIAGNOSIS_CONFIDENCE
    ):

        return {

            "decision":
                "HUMAN_REVIEW",

            "approved":
                False,

            "final_action":
                "HUMAN_REVIEW",

            "reason":
                "The investigation confidence is "
                "too low for automatic action.",

            "policy_flags": [
                "LOW_DIAGNOSIS_CONFIDENCE"
            ]
        }


    # ========================================================
    # POLICY CHECK 3
    # HIGH VALUE INVOICE
    # ========================================================
    #
    # IMPORTANT SAFETY RULE:
    #
    # Even if the AI is extremely confident, it cannot
    # autonomously act on high-value financial cases.
    # ========================================================

    if (
        invoice_amount
        >=
        HIGH_VALUE_THRESHOLD
    ):

        return {

            "decision":
                "HUMAN_REVIEW",

            "approved":
                False,

            "final_action":
                "HUMAN_REVIEW",

            "reason":
                "High-value financial cases require "
                "human approval before action.",

            "policy_flags": [
                "HIGH_VALUE_INVOICE"
            ]
        }


    # ========================================================
    # POLICY CHECK 4
    # HIGH-RISK ACTION
    # ========================================================
    #
    # Actions such as escalation or payment-plan negotiation
    # can materially affect the customer relationship.
    #
    # These ALWAYS require human approval.
    # ========================================================

    if action in HIGH_RISK_ACTIONS:

        return {

            "decision":
                "HUMAN_REVIEW",

            "approved":
                False,

            "final_action":
                "HUMAN_REVIEW",

            "reason":
                "This action can materially affect "
                "the customer relationship and requires "
                "human approval.",

            "policy_flags": [
                "HIGH_RISK_ACTION"
            ]
        }


    # ========================================================
    # POLICY CHECK 5
    # LOW PAYMENT PROBABILITY
    # ========================================================
    #
    # This is intentionally NOT:
    #
    #     low probability → always human review
    #
    # Instead:
    #
    # LOW PROBABILITY
    #        ↓
    # Is the action safe?
    #        ↓
    #   YES       NO
    #    ↓         ↓
    # AUTO      HUMAN
    #
    # Example:
    #
    # 28% probability
    # + PO mismatch
    # + document reconciliation
    #
    # → AUTO APPROVED
    #
    # But:
    #
    # 28% probability
    # + payment plan
    #
    # → HUMAN REVIEW
    # ========================================================

    if (
        payment_probability
        <
        LOW_PAYMENT_PROBABILITY
    ):

        if action not in SAFE_ADMINISTRATIVE_ACTIONS:

            return {

                "decision":
                    "HUMAN_REVIEW",

                "approved":
                    False,

                "final_action":
                    "HUMAN_REVIEW",

                "reason":
                    "Payment likelihood is low and "
                    "the recommended action requires "
                    "additional human judgment.",

                "policy_flags": [
                    "LOW_PAYMENT_PROBABILITY"
                ]
            }


    # ========================================================
    # POLICY CHECK 6
    # UNKNOWN ACTION
    # ========================================================
    #
    # The safest default for an action the policy engine does
    # not recognize is HUMAN_REVIEW.
    # ========================================================

    known_actions = (
        SAFE_ADMINISTRATIVE_ACTIONS
        |
        HIGH_RISK_ACTIONS
    )


    if action not in known_actions:

        return {

            "decision":
                "HUMAN_REVIEW",

            "approved":
                False,

            "final_action":
                "HUMAN_REVIEW",

            "reason":
                "The recommended action is not explicitly "
                "approved by the CollectIQ policy engine.",

            "policy_flags": [
                "UNKNOWN_ACTION"
            ]
        }


    # ========================================================
    # ALL POLICY CHECKS PASSED
    # ========================================================

    return {

        "decision":
            "AUTO_APPROVED",

        "approved":
            True,

        "final_action":
            action,

        "reason":
            "The recommendation passed all configured "
            "policy checks.",

        "policy_flags": []
    }


# ============================================================
# POLICY SUMMARY
# ============================================================
#
# IMPORTANT:
# Your existing test_policy.py imports policy_summary().
# Therefore this function MUST remain available.
# ============================================================

def policy_summary():

    return {

        "high_value_threshold":
            HIGH_VALUE_THRESHOLD,

        "low_payment_probability":
            LOW_PAYMENT_PROBABILITY,

        "low_diagnosis_confidence":
            LOW_DIAGNOSIS_CONFIDENCE,

        "safe_administrative_actions":
            sorted(
                SAFE_ADMINISTRATIVE_ACTIONS
            ),

        "high_risk_actions":
            sorted(
                HIGH_RISK_ACTIONS
            )
    }


# ============================================================
# COMPATIBILITY ALIAS
# ============================================================
#
# Some earlier CollectIQ files may use explain_policy().
# Keep it available so older code doesn't break.
# ============================================================

def explain_policy():

    return policy_summary()


# ============================================================
# DIRECT POLICY TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 70)
    print("COLLECTIQ POLICY ENGINE")
    print("=" * 70)


    print()

    print(
        "High-value threshold:",
        f"₹{HIGH_VALUE_THRESHOLD:,.0f}"
    )


    print(
        "Low payment probability:",
        f"{LOW_PAYMENT_PROBABILITY:.0%}"
    )


    print(
        "Low diagnosis confidence:",
        f"{LOW_DIAGNOSIS_CONFIDENCE:.0%}"
    )


    print()
    print(
        "Safe administrative actions:"
    )


    for action in sorted(
        SAFE_ADMINISTRATIVE_ACTIONS
    ):

        print(
            f"  - {action}"
        )


    print()
    print(
        "High-risk actions:"
    )


    for action in sorted(
        HIGH_RISK_ACTIONS
    ):

        print(
            f"  - {action}"
        )

    # ============================================================
# BACKWARD COMPATIBILITY
# ============================================================

# ============================================================
# POLICY SUMMARY
# ============================================================
#
# Compatible with test_policy.py
#
# test_policy.py calls:
#
#     policy_summary(policy)
#
# Therefore this function accepts the policy result and
# prints a human-readable summary.
# ============================================================

def policy_summary(policy=None):

    # --------------------------------------------------------
    # If no policy result is supplied, return configuration
    # information.
    # --------------------------------------------------------

    if policy is None:

        return {
            "high_value_threshold":
                HIGH_VALUE_THRESHOLD,

            "low_payment_probability":
                LOW_PAYMENT_PROBABILITY,

            "low_diagnosis_confidence":
                LOW_DIAGNOSIS_CONFIDENCE,

            "safe_administrative_actions":
                sorted(
                    SAFE_ADMINISTRATIVE_ACTIONS
                ),

            "high_risk_actions":
                sorted(
                    HIGH_RISK_ACTIONS
                )
        }


    # --------------------------------------------------------
    # Extract policy result
    # --------------------------------------------------------

    decision = policy.get(
        "decision",
        "UNKNOWN"
    )

    approved = policy.get(
        "approved",
        False
    )

    final_action = policy.get(
        "final_action",
        "UNKNOWN"
    )

    reason = policy.get(
        "reason",
        "No reason provided."
    )

    flags = policy.get(
        "policy_flags",
        []
    )


    # --------------------------------------------------------
    # Print policy summary
    # --------------------------------------------------------

    print()
    print(
        "POLICY SUMMARY"
    )
    print(
        "-" * 70
    )

    print(
        f"Decision:      {decision}"
    )

    print(
        f"Approved:      {approved}"
    )

    print(
        f"Final action:  {final_action}"
    )

    print(
        f"Reason:        {reason}"
    )


    if flags:

        print(
            "Policy flags:"
        )

        for flag in flags:

            print(
                f"  - {flag}"
            )

    else:

        print(
            "Policy flags:  None"
        )

    print(
        "-" * 70
    )


    # --------------------------------------------------------
    # Return the same policy object
    # --------------------------------------------------------
    #
    # This keeps the function useful to other code as well.
    # --------------------------------------------------------

    return policy

def explain_policy():

    return {
        "high_value_threshold":
            HIGH_VALUE_THRESHOLD,

        "low_payment_probability":
            LOW_PAYMENT_PROBABILITY,

        "low_diagnosis_confidence":
            LOW_DIAGNOSIS_CONFIDENCE,

        "safe_administrative_actions":
            sorted(
                SAFE_ADMINISTRATIVE_ACTIONS
            ),

        "high_risk_actions":
            sorted(
                HIGH_RISK_ACTIONS
            )
    }

    # ========================================================
    # INTERNAL DEMO
    # ========================================================

    print()
    print("=" * 70)
    print("POLICY SELF TEST")
    print("=" * 70)


    demo_invoice = {

        "invoice_id":
            "INV_POLICY_TEST",

        "invoice_amount":
            150000
    }


    demo_investigation = {

        "payment_probability":
            0.28,

        "diagnosis": {

            "diagnosis":
                "PO_MISMATCH",

            "confidence":
                0.91,

            "reason":
                "Purchase order mismatch detected."
        },

        "recommended_action": {

            "action":
                "REQUEST_DOCUMENT_RECONCILIATION",

            "priority":
                "HIGH",

            "reason":
                "Resolve PO mismatch."
        }
    }


    result = evaluate_policy(
        demo_invoice,
        demo_investigation
    )


    print()
    print(
        "Demo result:"
    )


    print(
        result
    )


    print()
    print("=" * 70)
    print("POLICY ENGINE READY")
    print("=" * 70)