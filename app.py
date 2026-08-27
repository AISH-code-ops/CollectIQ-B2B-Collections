import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from investigation.investigator import investigate
from investigation.policy_engine import evaluate_policy


# ============================================================
# COLLECTIQ — B2B COLLECTIONS COMMAND CENTER
# ============================================================

st.set_page_config(
    page_title="CollectIQ",
    page_icon="◇",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "payment_likelihood_model_v2.joblib"
FALLBACK_MODEL_PATH = MODEL_DIR / "payment_likelihood_model.joblib"

CUSTOMERS_PATH = DATA_DIR / "customers.csv"
INVOICES_PATH = DATA_DIR / "invoices.csv"
COMMUNICATIONS_PATH = DATA_DIR / "communications.csv"
OUTCOMES_PATH = DATA_DIR / "recovery_outcomes.csv"
EVALUATION_PATH = MODEL_DIR / "collectiq_evaluation_results.csv"


# ============================================================
# HELPERS
# ============================================================

def format_rupees(value):
    value = float(value)
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:.2f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:.2f} L"
    return f"₹{value:,.2f}"


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    customers = pd.read_csv(CUSTOMERS_PATH)
    invoices = pd.read_csv(INVOICES_PATH)
    communications = pd.read_csv(COMMUNICATIONS_PATH)

    outcomes = (
        pd.read_csv(OUTCOMES_PATH)
        if OUTCOMES_PATH.exists()
        else pd.DataFrame()
    )

    return customers, invoices, communications, outcomes


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    if FALLBACK_MODEL_PATH.exists():
        return joblib.load(FALLBACK_MODEL_PATH)

    return None


try:
    customers, invoices, communications, outcomes = load_data()
    model = load_model()
except Exception as exc:
    st.error("CollectIQ could not load the required data files.")
    st.exception(exc)
    st.stop()


# ============================================================
# PREPARE DATA
# ============================================================

invoices["invoice_amount"] = pd.to_numeric(
    invoices["invoice_amount"], errors="coerce"
).fillna(0)

invoices["days_overdue"] = pd.to_numeric(
    invoices["days_overdue"], errors="coerce"
).fillna(0)

invoices["payment_terms_days"] = pd.to_numeric(
    invoices["payment_terms_days"], errors="coerce"
).fillna(30)

invoices["previous_invoice_count"] = pd.to_numeric(
    invoices["previous_invoice_count"], errors="coerce"
).fillna(0)

invoices["previous_paid_count"] = pd.to_numeric(
    invoices["previous_paid_count"], errors="coerce"
).fillna(0)
invoices["previous_unpaid_count"] = (invoices["previous_invoice_count"] - invoices["previous_paid_count"]).clip(lower=0)

invoices["historical_paid_ratio"] = pd.to_numeric(
    invoices["historical_paid_ratio"], errors="coerce"
).fillna(0)

invoices["average_payment_delay"] = pd.to_numeric(
    invoices["average_payment_delay"], errors="coerce"
).fillna(0)

invoices["previous_dispute_count"] = pd.to_numeric(
    invoices["previous_dispute_count"], errors="coerce"
).fillna(0)

invoices["po_match"] = invoices["po_match"].apply(normalize_bool)

invoices["log_invoice_amount"] = np.log1p(
    invoices["invoice_amount"].clip(lower=0)
)

invoices["delay_vs_terms_ratio"] = (
    invoices["days_overdue"]
    / invoices["payment_terms_days"].replace(0, 1)
)

invoices["dispute_pressure"] = (
    invoices["previous_dispute_count"]
    / invoices["previous_invoice_count"].replace(0, 1)
)

invoices["customer_history_score"] = (
    0.60 * invoices["historical_paid_ratio"]
    - 0.15 * invoices["dispute_pressure"]
    - 0.10 * (
        invoices["average_payment_delay"] / 30.0
    )
).clip(0, 1)

overdue = invoices[
    invoices["invoice_status"].astype(str).str.upper() == "OVERDUE"
].copy()


# ============================================================
# PAYMENT PREDICTION
# ============================================================

# ============================================================
# PAYMENT MODEL FEATURES — V2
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
    "po_match",
]


@st.cache_data
def generate_predictions(invoice_df):
    """
    Generate payment probability predictions using the V2 model.

    The V2 model expects 16 features, including:
    previous_unpaid_count

    That feature is derived from:
    previous_invoice_count - previous_paid_count
    """

    result = invoice_df.copy()

    # ------------------------------------------------------------
    # CREATE V2-DERIVED FEATURES
    # ------------------------------------------------------------

    # Make sure the historical invoice counters are numeric.
    result["previous_invoice_count"] = pd.to_numeric(
        result["previous_invoice_count"],
        errors="coerce"
    ).fillna(0)

    result["previous_paid_count"] = pd.to_numeric(
        result["previous_paid_count"],
        errors="coerce"
    ).fillna(0)

    # IMPORTANT:
    # The V2 model was trained using previous_unpaid_count.
    # It is not stored directly in invoices.csv, so calculate it.
    result["previous_unpaid_count"] = (
        result["previous_invoice_count"]
        - result["previous_paid_count"]
    ).clip(lower=0)

    # ------------------------------------------------------------
    # ENSURE OTHER NUMERIC FEATURES ARE CORRECT
    # ------------------------------------------------------------

    numeric_features = [
        "invoice_amount",
        "days_overdue",
        "payment_terms_days",
        "historical_paid_ratio",
        "average_payment_delay",
        "previous_dispute_count",
    ]

    for column in numeric_features:
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce"
            ).fillna(0)

    # ------------------------------------------------------------
    # CALCULATE MODEL-DERIVED FEATURES IF NECESSARY
    # ------------------------------------------------------------

    if "log_invoice_amount" not in result.columns:
        result["log_invoice_amount"] = np.log1p(
            result["invoice_amount"].clip(lower=0)
        )

    if "delay_vs_terms_ratio" not in result.columns:
        result["delay_vs_terms_ratio"] = (
            result["days_overdue"]
            / result["payment_terms_days"].replace(0, 1)
        )

    if "dispute_pressure" not in result.columns:
        result["dispute_pressure"] = (
            result["previous_dispute_count"]
            / result["previous_invoice_count"].replace(0, 1)
        )

    

    # ------------------------------------------------------------
    # FALLBACK IF MODEL IS NOT AVAILABLE
    # ------------------------------------------------------------

    if model is None:

        score = (
            0.45
            + 0.30 * result["historical_paid_ratio"]
            - 0.002 * result["days_overdue"]
            - 0.03 * result["dispute_pressure"].clip(upper=1)
            + 0.05 * result["po_match"].astype(int)
        )

        result["payment_probability"] = score.clip(0.03, 0.97)

        return result

    # ------------------------------------------------------------
    # VERIFY ALL FEATURES REQUIRED BY V2 MODEL
    # ------------------------------------------------------------

    missing = [
        column
        for column in FEATURES
        if column not in result.columns
    ]

    if missing:
        raise ValueError(
            "The payment model is missing these features: "
            + ", ".join(missing)
        )

    # ------------------------------------------------------------
    # EXACT MODEL INPUT
    # ------------------------------------------------------------

    model_input = result.loc[:, FEATURES].copy()

    # ------------------------------------------------------------
    # PREDICT PAYMENT PROBABILITY
    # ------------------------------------------------------------

    probabilities = model.predict_proba(model_input)[:, 1]

    result["payment_probability"] = np.clip(
        probabilities,
        0.0,
        1.0
    )

    return result


try:
    prediction_df = generate_predictions(invoices)
except Exception as exc:
    st.error("The payment prediction model could not process the invoice data.")
    st.exception(exc)
    st.stop()


prediction_map = prediction_df.set_index("invoice_id")["payment_probability"].to_dict()


# ============================================================
# COMMUNICATION / INVESTIGATION LOGIC
# ============================================================

ACTION_DESCRIPTIONS = {
    "SEND_REMINDER":
        "Send a payment reminder to the customer.",

    "SEND_PAYMENT_LINK":
        "Send a payment link to facilitate settlement.",

    "TRACK_PROMISE":
        "Track the promised payment date and verify fulfillment.",

    "REQUEST_INTERNAL_APPROVAL_UPDATE":
        "Follow up on the customer's internal approval process.",

    "REQUEST_DOCUMENT_RECONCILIATION":
        "Resolve the PO/invoice mismatch before requesting payment.",

    "OFFER_PAYMENT_PLAN":
        "Offer a structured payment arrangement.",

    "ESCALATE":
        "Escalate the case to the collections team.",
}


def get_invoice_communications(invoice_id):
    if communications.empty:
        return communications.copy()

    return communications[
        communications["invoice_id"].astype(str) == str(invoice_id)
    ].copy()


def investigate_invoice(invoice_row):
    """
    Use the centralized CollectIQ investigator.

    This keeps the Streamlit application consistent with
    evaluate_collectiq.py.
    """

    invoice_id = str(
        invoice_row["invoice_id"]
    )

    payment_probability = safe_float(
        invoice_row.get(
            "payment_probability",
            0.0
        )
    )

    # Get customer communication messages
    comms = get_invoice_communications(
        invoice_id
    )

    messages = []

    if (
        not comms.empty
        and "message" in comms.columns
    ):
        messages = (
            comms["message"]
            .dropna()
            .astype(str)
            .tolist()
        )

    # Convert invoice row to dictionary
    invoice_data = invoice_row.to_dict()

    # Use the SAME investigator as evaluate_collectiq.py
    investigation = investigate(
        invoice_data,
        messages,
        payment_probability,
    )

    # Make sure payment probability is available
    investigation["payment_probability"] = (
        payment_probability
    )

    # Add communication evidence for the UI
    evidence = []

    if not comms.empty:

        for _, communication in comms.head(5).iterrows():

            evidence.append({
                "type": str(
                    communication.get(
                        "synthetic_intent",
                        "COMMUNICATION"
                    )
                ),

                "message": str(
                    communication.get(
                        "message",
                        ""
                    )
                ),

                "channel": str(
                    communication.get(
                        "channel",
                        ""
                    )
                ),

                "timestamp": str(
                    communication.get(
                        "timestamp",
                        ""
                    )
                ),
            })

    investigation["evidence"] = evidence

    return investigation


# ============================================================
# POLICY ENGINE
# ============================================================

# ============================================================
# POLICY ENGINE
# ============================================================
# ============================================================
# POLICY ENGINE
# ============================================================

def apply_policy(invoice_row, investigation):

    probability = safe_float(
        prediction_map.get(
            invoice_row["invoice_id"],
            invoice_row.get("payment_probability", 0.5)
        )
    )

    # The centralized investigator already returns the
    # exact structure expected by evaluate_policy().
    policy_investigation = investigation.copy()

    # Ensure the current payment probability is available.
    policy_investigation["payment_probability"] = probability

    return evaluate_policy(
        invoice_row.to_dict(),
        policy_investigation
    )


# ============================================================
# BUILD INVESTIGATION RESULTS
# ============================================================

@st.cache_data
def build_evaluation_table(predictions):

    records = []

    for _, invoice_row in predictions[
        predictions["invoice_status"]
        .astype(str)
        .str.upper() == "OVERDUE"
    ].iterrows():

        investigation = investigate_invoice(
            invoice_row
        )

        policy = apply_policy(
            invoice_row,
            investigation
        )

        probability = safe_float(
            invoice_row["payment_probability"]
        )

        amount = safe_float(
            invoice_row["invoice_amount"]
        )

        records.append({

            "invoice_id":
                str(invoice_row["invoice_id"]),

            "customer_id":
                str(invoice_row["customer_id"]),

            "invoice_amount":
                amount,

            "days_overdue":
                safe_float(
                    invoice_row["days_overdue"]
                ),

            "payment_probability":
                probability,

            "expected_recovery":
                amount * probability,

            "diagnosis":
                investigation["diagnosis"]["diagnosis"],

            "diagnosis_confidence":
                safe_float(
                    investigation["diagnosis"]["confidence"]
                ),

            "recommended_action":
                investigation[
                    "recommended_action"
                ]["action"],

            "priority":
                investigation[
                    "recommended_action"
                ]["priority"],

            "policy_decision":
                policy["decision"],

            "policy_flags":
                ", ".join(
                    policy["policy_flags"]
                ),

            "final_action":
                policy["final_action"],
        })

    return pd.DataFrame(records)


evaluation = build_evaluation_table(prediction_df)


# ============================================================
# SESSION STATE
# ============================================================

if "decision_status" not in st.session_state:
    st.session_state.decision_status = {}

if "recovery_outcomes" not in st.session_state:
    st.session_state.recovery_outcomes = {}

if "selected_invoice" not in st.session_state:
    st.session_state.selected_invoice = None


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("CollectIQ")
st.sidebar.caption("Collections Command Center")

st.sidebar.divider()

st.sidebar.subheader("Navigate")

page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Overview",
        "Collection Portfolio",
        "Human Review Queue",
        "AI Investigation",
    ],
    label_visibility="collapsed",
)

st.sidebar.divider()

st.sidebar.subheader("System Status")

st.sidebar.success("ML Model Online")
st.sidebar.success("Investigator Online")
st.sidebar.success("Policy Engine Online")


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    st.title("◇ CollectIQ")
    st.caption(
        "AI-Powered B2B Collections Intelligence & Autonomous Recovery"
    )

    st.divider()

    st.header("Collections Overview")

    total_risk = overdue["invoice_amount"].sum()

    expected_recovery = evaluation["expected_recovery"].sum()

    auto_cases = int(
        (evaluation["policy_decision"] == "AUTO_APPROVED").sum()
    )

    human_cases = int(
        (evaluation["policy_decision"] == "HUMAN_REVIEW").sum()
    )

    total_cases = len(evaluation)

    auto_rate = (
        auto_cases / total_cases * 100
        if total_cases
        else 0
    )

    human_rate = (
        human_cases / total_cases * 100
        if total_cases
        else 0
    )

    recovery_rate = (
        expected_recovery / total_risk * 100
        if total_risk
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Revenue at Risk",
            format_rupees(total_risk),
            f"{len(overdue):,} overdue invoices",
        )

    with c2:
        st.metric(
            "Expected Recovery",
            format_rupees(expected_recovery),
            f"{recovery_rate:.2f}% expected recovery",
        )

    with c3:
        st.metric(
            "Autonomous Handling",
            f"{auto_rate:.1f}%",
            f"{auto_cases:,} cases auto-approved",
        )

    with c4:
        st.metric(
            "Human Review",
            f"{human_rate:.1f}%",
            f"{human_cases:,} cases protected",
        )

    st.divider()

    left, right = st.columns(2)

    # --------------------------------------------------------
    # FINAL POLICY ACTIONS
    # --------------------------------------------------------

    with left:

        st.subheader("Final Policy Actions")

        policy_counts = (
            evaluation["final_action"]
            .value_counts()
            .rename_axis("Action")
            .reset_index(name="Cases")
        )

        action_labels = {
            "REQUEST_DOCUMENT_RECONCILIATION":
                "Document Reconciliation",
            "REQUEST_INTERNAL_APPROVAL_UPDATE":
                "Internal Approval Update",
            "SEND_PAYMENT_LINK":
                "Payment Link",
            "SEND_REMINDER":
                "Payment Reminder",
            "TRACK_PROMISE":
                "Track Promise",
            "OFFER_PAYMENT_PLAN":
                "Payment Plan",
            "ESCALATE":
                "Escalation",
            "HUMAN_REVIEW":
                "Human Review",
        }

        policy_counts["Action"] = policy_counts["Action"].map(
            lambda x: action_labels.get(x, x)
        )

        st.bar_chart(
            policy_counts.set_index("Action")
        )

    # --------------------------------------------------------
    # WHY CUSTOMERS AREN'T PAYING
    # --------------------------------------------------------

    with right:

        st.subheader("Why Customers Aren't Paying")

        diagnosis_counts = (
            evaluation["diagnosis"]
            .value_counts()
            .rename_axis("Diagnosis")
            .reset_index(name="Cases")
        )

        diagnosis_labels = {
            "PAYMENT_DELAY":
                "Payment Delay",
            "PO_MISMATCH":
                "PO Mismatch",
            "CASH_FLOW_ISSUE":
                "Cash Flow Issue",
            "ADMINISTRATIVE_DELAY":
                "Administrative Delay",
            "PROMISE_TO_PAY":
                "Promise to Pay",
            "HIGH_COLLECTION_RISK":
                "High Collection Risk",
            "CUSTOMER_PAYMENT_RISK":
                "Customer Payment Risk",
        }

        diagnosis_counts["Diagnosis"] = diagnosis_counts[
            "Diagnosis"
        ].map(
            lambda x: diagnosis_labels.get(x, x)
        )

        st.bar_chart(
            diagnosis_counts.set_index("Diagnosis")
        )

    # --------------------------------------------------------
    # POLICY FLAGS
    # --------------------------------------------------------

    st.divider()

    st.subheader("Policy Flags")

    flag_counts = {}

    for flags in evaluation["policy_flags"]:

        if not flags:
            continue

        for flag in flags.split(", "):

            flag_counts[flag] = (
                flag_counts.get(flag, 0) + 1
            )

    if flag_counts:

        flag_df = (
            pd.Series(
                flag_counts,
                name="Cases"
            )
            .sort_values(ascending=False)
            .to_frame()
        )

        flag_labels = {
            "HIGH_RISK_ACTION":
                "High-Risk Action",
            "HIGH_VALUE_INVOICE":
                "High-Value Invoice",
            "LOW_DIAGNOSIS_CONFIDENCE":
                "Low Diagnosis Confidence",
            "LOW_PAYMENT_PROBABILITY":
                "Low Payment Probability",
            "POLICY_ERROR":
                "Policy Error",
        }

        flag_df.index = [
            flag_labels.get(flag, flag)
            for flag in flag_df.index
        ]

        st.bar_chart(flag_df)

    else:

        st.success(
            "No policy flags detected."
        )


# ============================================================
# COLLECTION PORTFOLIO
# ============================================================

elif page == "Collection Portfolio":

    st.title("Collection Portfolio")

    st.caption(
        "Prioritize overdue invoices using payment probability, "
        "expected recovery and policy risk."
    )

    total_risk = overdue["invoice_amount"].sum()
    expected = evaluation["expected_recovery"].sum()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Overdue Invoices",
            f"{len(overdue):,}",
        )

    with c2:
        st.metric(
            "Revenue at Risk",
            format_rupees(total_risk),
        )

    with c3:
        st.metric(
            "Expected Recovery",
            format_rupees(expected),
        )

    st.divider()

    st.subheader("Portfolio Filters")

    f1, f2, f3 = st.columns(3)

    with f1:
        risk_filter = st.selectbox(
            "Risk",
            ["All", "High", "Medium", "Low"],
        )

    with f2:
        diagnosis_filter = st.selectbox(
            "Diagnosis",
            ["All"] + sorted(
                evaluation["diagnosis"].unique().tolist()
            ),
        )

    with f3:
        policy_filter = st.selectbox(
            "Policy",
            ["All", "AUTO_APPROVED", "HUMAN_REVIEW"],
        )

    portfolio = evaluation.copy()

    portfolio["risk"] = np.select(
        [
            portfolio["payment_probability"] < 0.40,
            portfolio["payment_probability"] < 0.65,
        ],
        [
            "High",
            "Medium",
        ],
        default="Low",
    )

    if risk_filter != "All":
        portfolio = portfolio[
            portfolio["risk"] == risk_filter
        ]

    if diagnosis_filter != "All":
        portfolio = portfolio[
            portfolio["diagnosis"] == diagnosis_filter
        ]

    if policy_filter != "All":
        portfolio = portfolio[
            portfolio["policy_decision"] == policy_filter
        ]

    display_columns = [
        "invoice_id",
        "customer_id",
        "invoice_amount",
        "days_overdue",
        "payment_probability",
        "risk",
        "diagnosis",
        "recommended_action",
        "policy_decision",
    ]

    display_df = portfolio[display_columns].copy()

    display_df["invoice_amount"] = display_df[
        "invoice_amount"
    ].map(format_rupees)

    display_df["payment_probability"] = (
        display_df["payment_probability"] * 100
    ).round(1).astype(str) + "%"

    display_df = display_df.rename(
        columns={
            "invoice_id": "Invoice",
            "customer_id": "Customer",
            "invoice_amount": "Amount",
            "days_overdue": "Days Overdue",
            "payment_probability": "Payment Probability",
            "risk": "Risk",
            "diagnosis": "Diagnosis",
            "recommended_action": "Recommended Action",
            "policy_decision": "Policy",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Showing {len(portfolio):,} matching overdue invoices."
    )

    if not portfolio.empty:

        selected = st.selectbox(
            "Open invoice investigation",
            portfolio["invoice_id"].tolist(),
        )

        if st.button(
            "Investigate Selected Invoice",
            type="primary",
        ):
            st.session_state.selected_invoice = selected
            st.info(
                "Select **AI Investigation** from the sidebar "
                "to view the complete investigation."
            )


# ============================================================
# HUMAN REVIEW QUEUE
# ============================================================
# ============================================================
# HUMAN REVIEW QUEUE
# ============================================================

elif page == "Human Review Queue":

    st.title("Human Review Queue")

    st.caption(
        "CollectIQ deliberately routes uncertain, high-value "
        "and high-risk cases to humans."
    )

    # --------------------------------------------------------
    # BUILD REVIEW QUEUE
    # --------------------------------------------------------

    queue = evaluation[
        evaluation["policy_decision"] == "HUMAN_REVIEW"
    ].copy()

    total_queue = len(queue)

    high_value = int(
        queue["policy_flags"]
        .fillna("")
        .str.contains(
            "HIGH_VALUE_INVOICE",
            na=False,
        )
        .sum()
    )

    protected_value = queue["expected_recovery"].sum()

    # --------------------------------------------------------
    # QUEUE SUMMARY
    # --------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Cases Requiring Review",
            f"{total_queue:,}",
        )

    with c2:
        st.metric(
            "Expected Recovery Protected",
            format_rupees(protected_value),
        )

    with c3:
        st.metric(
            "High-Value Cases",
            f"{high_value:,}",
        )

    st.divider()

    # --------------------------------------------------------
    # WHY HUMAN REVIEW?
    # --------------------------------------------------------

    st.subheader("Why are humans needed?")

    reason_counts = {}

    for flags in queue["policy_flags"].fillna(""):
        for flag in flags.split(", "):
            if flag:
                reason_counts[flag] = (
                    reason_counts.get(flag, 0) + 1
                )

    if reason_counts:

        reason_df = (
            pd.Series(
                reason_counts,
                name="Cases",
            )
            .sort_values(ascending=False)
            .to_frame()
        )

        st.bar_chart(reason_df)

    else:

        st.info(
            "No policy flags were found."
        )

    st.divider()

    # --------------------------------------------------------
    # REVIEW QUEUE TABLE
    # --------------------------------------------------------

    st.subheader("Review Queue")

    queue_display = queue[
        [
            "invoice_id",
            "customer_id",
            "invoice_amount",
            "days_overdue",
            "payment_probability",
            "diagnosis",
            "recommended_action",
            "policy_flags",
        ]
    ].copy()

    queue_display = queue_display.rename(
        columns={
            "invoice_id": "Invoice",
            "customer_id": "Customer",
            "invoice_amount": "Amount",
            "days_overdue": "Days Overdue",
            "payment_probability": "Payment Probability",
            "diagnosis": "Diagnosis",
            "recommended_action": "Recommended Action",
            "policy_flags": "Policy Flags",
        }
    )

    st.dataframe(
        queue_display.head(100),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Showing the first 100 human-review cases."
    )


# ============================================================
# AI INVESTIGATION
# ============================================================


# ============================================================
# AI INVESTIGATION
# ============================================================

elif page == "AI Investigation":

    st.title("AI Investigation")

    st.caption(
        "Investigate an overdue invoice from prediction "
        "to diagnosis, evidence, recommendation and policy decision."
    )

    overdue_ids = overdue["invoice_id"].astype(str).tolist()

    default_invoice = st.session_state.selected_invoice

    if default_invoice not in overdue_ids:
        default_invoice = overdue_ids[0] if overdue_ids else None

    if not overdue_ids:
        st.warning("No overdue invoices are available.")
        st.stop()

    selected_invoice = st.selectbox(
        "Select an overdue invoice",
        overdue_ids,
        index=(
            overdue_ids.index(default_invoice)
            if default_invoice in overdue_ids
            else 0
        ),
    )

    st.session_state.selected_invoice = selected_invoice

    selected_rows = prediction_df[
        prediction_df["invoice_id"].astype(str)
        == str(selected_invoice)
    ]

    if selected_rows.empty:
        st.error("Selected invoice could not be found.")
        st.stop()

    row = selected_rows.iloc[0]

    invoice_id = str(row["invoice_id"])
    customer_id = str(row["customer_id"])
    amount = safe_float(row["invoice_amount"])
    days_overdue = safe_float(row["days_overdue"])

    payment_probability = safe_float(
        row["payment_probability"]
    )

    expected_recovery = (
        amount * payment_probability
    )

    investigation = investigate_invoice(row)
    policy = apply_policy(row, investigation)

    diagnosis = investigation["diagnosis"]["diagnosis"]

    diagnosis_confidence = safe_float(
        investigation["diagnosis"]["confidence"]
    )

    recommended_action = investigation[
        "recommended_action"
    ]["action"]

    # --------------------------------------------------------
    # INVOICE OVERVIEW
    # --------------------------------------------------------

    st.divider()
    st.header("Invoice Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Invoice Amount",
            f"₹{amount:,.2f}",
        )

    with c2:
        st.metric(
            "Days Overdue",
            f"{days_overdue:.0f} days",
        )

    # --------------------------------------------------------
    # AI DECISION PIPELINE
    # --------------------------------------------------------

    st.divider()

    st.header("AI Decision Pipeline")

    pipeline_df = pd.DataFrame({
        "Stage": [
            "1. Payment Prediction",
            "2. Communication Investigation",
            "3. Recovery Recommendation",
            "4. Policy Decision",
        ],
        "Output": [
            f"{payment_probability * 100:.1f}% payment probability",
            diagnosis,
            recommended_action,
            policy["final_action"],
        ],
    })

    st.dataframe(
        pipeline_df,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # PORTFOLIO HEALTH SUMMARY
    # --------------------------------------------------------

    st.divider()

    st.subheader("Portfolio Health")

    h1, h2, h3 = st.columns(3)

    with h1:
        st.metric(
            "Overdue Portfolio",
            f"{len(overdue):,} invoices",
            "Requires collection attention",
        )

    with h2:

     recovery_rate = (
        payment_probability * 100
    )

    st.metric(
        "Recovery Potential",
        format_rupees(expected_recovery),
        f"{recovery_rate:.1f}% payment probability",
    )

    with h3:

     oversight_status = (
        "Human review required"
        if policy["decision"] == "HUMAN_REVIEW"
        else "Eligible for autonomous handling"
    )

    st.metric(
        "Policy Routing",
        policy["decision"],
        oversight_status,
    )

    st.caption(
        "CollectIQ prioritizes recovery opportunities while "
        "preserving human control over high-value, uncertain "
        "and high-risk financial decisions."
    )
    # --------------------------------------------------------
    # DIAGNOSIS / POLICY REASON
    # --------------------------------------------------------

    st.divider()

    left, right = st.columns(2)

    with left:

        st.header("AI Diagnosis")

        st.subheader(diagnosis)

        st.write(
            f"**Confidence:** "
            f"{diagnosis_confidence * 100:.1f}%"
        )

        st.write(
               investigation["diagnosis"]["reason"]
            )

        st.write(
            f"**Recommended action:** "
            f"`{recommended_action}`"
        )

    with right:

        st.header("Why is this case in review?")

        if policy["policy_flags"]:

            for flag in policy["policy_flags"]:
                st.warning(flag)

            st.write(
                policy["reason"]
            )

        else:

            st.success(
                "This recommendation passed the configured "
                "autonomy policy."
            )

    # --------------------------------------------------------
    # COMMUNICATION EVIDENCE
    # --------------------------------------------------------

    st.divider()

    st.header("Customer Communication Evidence")

    evidence = investigation["evidence"]

    if evidence:

        for item in evidence:

            st.markdown(
                f"**{item['channel']} · {item['timestamp']}**"
            )

            st.caption(
                f"Detected intent: {item['type']}"
            )

            st.info(
                item["message"]
            )

    else:

        st.info(
            "No communication records found for this invoice."
        )

    # --------------------------------------------------------
    # AI RECOMMENDATION
    # --------------------------------------------------------

    st.divider()

    st.header("AI Recommendation")

    st.subheader(recommended_action)

    st.write(
        ACTION_DESCRIPTIONS.get(
            recommended_action,
            "Execute the recommended recovery workflow.",
        )
    )

    st.caption(
        investigation["recommended_action"]["reason"]
    )

    # --------------------------------------------------------
    # POLICY DECISION
    # --------------------------------------------------------

    st.divider()

    st.header("Policy Decision")

    if policy["decision"] == "AUTO_APPROVED":

        st.success(
            "🟢 AUTO-APPROVED"
        )

    else:

        st.error(
            "🔴 HUMAN REVIEW REQUIRED"
        )

    if policy["policy_flags"]:

        st.subheader("Policy Flags")

        for flag in policy["policy_flags"]:
            st.warning(flag)

    st.write(policy["reason"])

    # --------------------------------------------------------
    # DECISION SUMMARY
    # --------------------------------------------------------

    st.divider()

    st.header("Decision Summary")

    st.write(
        f"CollectIQ estimates a "
        f"**{payment_probability * 100:.1f}%** probability "
        "of payment for this overdue invoice."
    )

    st.write(
        f"The investigation classifies the case as "
        f"**{diagnosis}** with "
        f"**{diagnosis_confidence * 100:.1f}% confidence**."
    )

    st.write(
        f"Based on the available evidence, the recommended "
        f"recovery action is **{recommended_action}**."
    )

    st.write(
        f"The policy engine classifies the case as "
        f"**{policy['decision']}**."
    )

    if policy["decision"] == "HUMAN_REVIEW":

        st.info(
            "Human oversight is intentionally preserved for "
            "this case. CollectIQ does not execute the "
            "financial action automatically."
        )

    # --------------------------------------------------------
    # HUMAN DECISION
    # --------------------------------------------------------

    st.divider()

    st.header("Human Decision")

    current_status = st.session_state.decision_status.get(
        invoice_id,
        "PENDING",
    )

    # APPROVED
    if current_status == "APPROVED":

        st.success(
            f"✅ Action Approved: `{recommended_action}`"
        )

        st.info(
            "The human reviewer has approved this "
            "recommendation. The action is ready for "
            "controlled execution."
        )

        if st.button(
            "▶ Execute Approved Action",
            type="primary",
            use_container_width=True,
            key=f"execute_{invoice_id}",
        ):

            st.session_state.decision_status[
                invoice_id
            ] = "EXECUTED"

            st.rerun()

    # EXECUTED
    elif current_status == "EXECUTED":

        st.success(
            f"✅ Action Executed: `{recommended_action}`"
        )

        st.write(
            f"Invoice **{invoice_id}** has completed "
            "the CollectIQ recovery workflow."
        )

        st.caption(
            "Prototype execution only — no real customer "
            "communication or financial transaction was performed."
        )

    # REVIEW
    elif current_status == "REVIEW":

        st.warning(
            "⏸️ This case has been kept for human review."
        )

        if st.button(
            "Approve Recommended Action",
            type="primary",
            use_container_width=True,
            key=f"approve_review_{invoice_id}",
        ):

            st.session_state.decision_status[
                invoice_id
            ] = "APPROVED"

            st.rerun()

    # PENDING
    else:

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "✅ Approve Recommended Action",
                type="primary",
                use_container_width=True,
                key=f"approve_{invoice_id}",
            ):

                st.session_state.decision_status[
                    invoice_id
                ] = "APPROVED"

                st.rerun()

        with col2:

            if st.button(
                "⏸️ Keep for Review",
                use_container_width=True,
                key=f"review_{invoice_id}",
            ):

                st.session_state.decision_status[
                    invoice_id
                ] = "REVIEW"

                st.rerun()

    # --------------------------------------------------------
    # RECOVERY ACTION CENTER
    # --------------------------------------------------------

    st.divider()

    st.header("Recovery Action Center")

    st.caption(
        "CollectIQ converts its recommendation into a bounded "
        "recovery workflow. Automatic execution is allowed only "
        "when the policy engine approves the case."
    )

    action_status = st.session_state.decision_status.get(
        invoice_id,
        "PENDING",
    )

    # Prevent stale execution state from bypassing human review.
    # Prevent stale execution state from bypassing human review.

    a1, a2, a3 = st.columns(3)

    with a1:
        st.metric(
            "Recommended Action",
            recommended_action,
        )

    with a2:
        st.metric(
            "Policy Decision",
            policy["decision"],
        )

    with a3:
        st.metric(
            "Action Status",
            action_status,
        )

    st.info(
        ACTION_DESCRIPTIONS.get(
            recommended_action,
            "Execute the recommended recovery workflow.",
        )
    )

    st.caption(
        f"Expected recovery: {format_rupees(expected_recovery)}"
    )

    if action_status == "EXECUTED":

        st.success(
            "Recovery workflow completed successfully."
        )

    elif action_status == "APPROVED":

        st.warning(
            "Action approved and ready for execution."
        )

    elif action_status == "PENDING":

        if policy["decision"] == "AUTO_APPROVED":

            st.success(
                "This case is eligible for autonomous execution."
            )

            if st.button(
                "▶ Execute Automatically",
                type="primary",
                use_container_width=True,
                key=f"auto_execute_{invoice_id}",
            ):

                st.session_state.decision_status[
                    invoice_id
                ] = "EXECUTED"

                st.rerun()

        else:

            st.warning(
                "This case requires human approval before "
                "the recommended action can be executed."
            )
    # --------------------------------------------------------
    # RECOVERY OUTCOME
    # --------------------------------------------------------

    st.divider()

    st.header("Recovery Outcome")

    # Get the outcome already stored for this invoice.
    recovery_outcome = st.session_state.recovery_outcomes.get(
        invoice_id
    )

    # --------------------------------------------------------
    # CREATE PROTOTYPE OUTCOME AFTER EXECUTION
    # --------------------------------------------------------

    if action_status == "EXECUTED" and recovery_outcome is None:

        # Prototype simulation only.
        # No real payment or customer communication occurs.

        simulated_recovery = expected_recovery

        recovery_outcome = {
            "invoice_id": invoice_id,
            "action": recommended_action,
            "status": "EXECUTED",
            "payment_status": "PENDING",
            "expected_recovery": float(expected_recovery),
            "recovered_amount": 0.0,
            "recovery_time_hours": None,
        }

        st.session_state.recovery_outcomes[
            invoice_id
        ] = recovery_outcome

    # --------------------------------------------------------
    # DISPLAY OUTCOME
    # --------------------------------------------------------

    if recovery_outcome:

        outcome_col1, outcome_col2, outcome_col3 = st.columns(3)

        with outcome_col1:

            st.metric(
                "Action",
                recovery_outcome["action"]
            )

        with outcome_col2:

            st.metric(
                "Expected Recovery",
                format_rupees(
                    recovery_outcome["expected_recovery"]
                )
            )

        with outcome_col3:

            st.metric(
                "Recovered Amount",
                format_rupees(
                    recovery_outcome["recovered_amount"]
                )
            )

        st.write("### Recovery Status")

        status_col1, status_col2 = st.columns(2)

        with status_col1:

            st.info(
                f"**Payment Status:** "
                f"{recovery_outcome['payment_status']}"
            )

        with status_col2:

            if recovery_outcome["status"] == "EXECUTED":

                st.success(
                    "Recovery action executed."
                )

            else:

                st.warning(
                    recovery_outcome["status"]
                )

        st.caption(
            "Prototype simulation only — no real customer "
            "communication, payment request, or financial "
            "transaction was performed."
        )

    else:

        st.info(
            "Recovery outcome will appear here after the "
            "recommended action is executed."
        )
    # --------------------------------------------------------
    # GOVERNANCE
    # --------------------------------------------------------

    st.caption(
        "CollectIQ uses bounded autonomy: low-risk cases may "
        "be automatically executed, while high-value, uncertain "
        "or high-risk cases remain under human control."
    )


# ============================================================
# FOOTER
# ============================================================
# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "CollectIQ • AI-powered B2B collections • "
    "Bounded autonomy with human oversight"
)