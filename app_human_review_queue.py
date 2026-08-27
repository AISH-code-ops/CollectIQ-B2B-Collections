# ============================================================
# COLLECTIQ — AI-POWERED B2B COLLECTIONS DASHBOARD
# ============================================================

import json
import os

import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="CollectIQ",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    .metric-card {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
        background: rgba(128,128,128,0.06);
        min-height: 130px;
    }

    .metric-title {
        font-size: 14px;
        opacity: 0.7;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 30px;
        font-weight: 700;
    }

    .metric-subtitle {
        font-size: 13px;
        opacity: 0.65;
        margin-top: 5px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .risk-high {
        padding: 5px 10px;
        border-radius: 20px;
        font-weight: 600;
    }

    .risk-medium {
        padding: 5px 10px;
        border-radius: 20px;
        font-weight: 600;
    }

    .risk-low {
        padding: 5px 10px;
        border-radius: 20px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================

RESULT_FILE = (
    "model/collectiq_evaluation_results.csv"
)

INVOICE_FILE = (
    "data/invoices.csv"
)

COMMUNICATION_FILE = (
    "data/communications.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    results = pd.read_csv(
        RESULT_FILE
    )

    invoices = pd.read_csv(
        INVOICE_FILE
    )

    communications = pd.read_csv(
        COMMUNICATION_FILE
    )

    return (
        results,
        invoices,
        communications
    )


# ============================================================
# CHECK FILES
# ============================================================

required_files = [
    RESULT_FILE,
    INVOICE_FILE,
    COMMUNICATION_FILE
]


missing_files = [
    file
    for file in required_files
    if not os.path.exists(file)
]


if missing_files:

    st.error(
        "Required files are missing:"
    )

    for file in missing_files:

        st.write(
            f"- `{file}`"
        )

    st.stop()


# ============================================================
# LOAD
# ============================================================

results, invoices, communications = load_data()


# ============================================================
# HEADER
# ============================================================

st.title(
    "◈ CollectIQ"
)

st.caption(
    "AI-Powered B2B Collections Intelligence & Autonomous Recovery"
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## CollectIQ"
    )

    st.caption(
        "Collections Command Center"
    )

    st.divider()

    page = st.radio(
        "Navigate",
        [
            "Executive Overview",
            "Collection Portfolio",
            "Human Review Queue",
            "AI Investigation"
        ]
    )

    st.divider()

    st.markdown(
        "### System Status"
    )

    st.success(
        "ML Model Online"
    )

    st.success(
        "Investigator Online"
    )

    st.success(
        "Policy Engine Online"
    )

    st.divider()

    st.caption(
        "CollectIQ Prototype"
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

total_invoices = len(
    results
)


total_at_risk = results[
    "invoice_amount"
].sum()


expected_recovery = results[
    "expected_recovery"
].sum()


auto_approved = results[
    results["approved"] == True
]


human_review = results[
    results["approved"] == False
]


auto_count = len(
    auto_approved
)


human_count = len(
    human_review
)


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


recovery_rate = (
    expected_recovery
    /
    total_at_risk
    *
    100
)


# ============================================================
# METRIC CARD
# ============================================================

def metric_card(title, value, subtitle=""):

    html = f"""
<div class="metric-card">
    <div class="metric-title">{title}</div>
    <div class="metric-value">{value}</div>
    <div class="metric-subtitle">{subtitle}</div>
</div>
"""

    st.markdown(
        html,
        unsafe_allow_html=True
    )


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    st.markdown(
        '<div class="section-title">'
        'Collections Overview'
        '</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # TOP METRICS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)


    with col1:

        metric_card(
            "Revenue at Risk",
            f"₹{total_at_risk / 10_000_000:.2f} Cr",
            f"{total_invoices:,} overdue invoices"
        )


    with col2:

        metric_card(
            "Expected Recovery",
            f"₹{expected_recovery / 10_000_000:.2f} Cr",
            f"{recovery_rate:.2f}% expected recovery"
        )


    with col3:

        metric_card(
            "Autonomous Handling",
            f"{auto_rate:.1f}%",
            f"{auto_count:,} cases auto-approved"
        )


    with col4:

        metric_card(
            "Human Review",
            f"{human_rate:.1f}%",
            f"{human_count:,} cases protected"
        )


    # --------------------------------------------------------
    # SECOND ROW
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        'AI Decision Pipeline'
        '</div>',
        unsafe_allow_html=True
    )


    col1, col2 = st.columns(2)


    with col1:

        action_counts = (
            results[
                "final_action"
            ]
            .value_counts()
        )

        st.subheader(
            "Final Policy Actions"
        )

        st.bar_chart(
            action_counts
        )


    with col2:

        diagnosis_counts = (
            results[
                "diagnosis"
            ]
            .value_counts()
        )

        st.subheader(
            "Why Customers Aren't Paying"
        )

        st.bar_chart(
            diagnosis_counts
        )


    # --------------------------------------------------------
    # SAFETY LAYER
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-title">'
        'AI Safety & Human Oversight'
        '</div>',
        unsafe_allow_html=True
    )


    flag_counts = {}


    for flags in results[
        "policy_flags"
    ].dropna():

        if not flags:

            continue

        for flag in str(
            flags
        ).split("|"):

            if not flag:

                continue

            flag_counts[flag] = (
                flag_counts.get(
                    flag,
                    0
                )
                + 1
            )


    if flag_counts:

        flag_df = pd.DataFrame(
            {
                "Cases": flag_counts
            }
        )

        st.bar_chart(
            flag_df
        )

    else:

        st.info(
            "No policy flags recorded."
        )


# ============================================================
# COLLECTION PORTFOLIO
# ============================================================

elif page == "Collection Portfolio":

    st.markdown(
        '<div class="section-title">'
        'Collection Portfolio'
        '</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------------
    # SEARCH
    # --------------------------------------------------------

    search = st.text_input(
        "Search invoice or customer",
        placeholder="INV_002723 or CUST_01964"
    )


    filtered = results.copy()


    if search:

        search = search.strip()


        filtered = filtered[
            filtered[
                "invoice_id"
            ]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
            |
            filtered[
                "customer_id"
            ]
            .astype(str)
            .str.contains(
                search,
                case=False,
                na=False
            )
        ]


    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)


    with col1:

        diagnosis_filter = st.multiselect(
            "Diagnosis",
            sorted(
                results[
                    "diagnosis"
                ].unique()
            )
        )


    with col2:

        policy_filter = st.multiselect(
            "Policy Decision",
            sorted(
                results[
                    "policy_decision"
                ].unique()
            )
        )


    with col3:

        min_probability = st.slider(
            "Minimum payment probability",
            0.0,
            1.0,
            0.0,
            0.05
        )


    if diagnosis_filter:

        filtered = filtered[
            filtered[
                "diagnosis"
            ].isin(
                diagnosis_filter
            )
        ]


    if policy_filter:

        filtered = filtered[
            filtered[
                "policy_decision"
            ].isin(
                policy_filter
            )
        ]


    filtered = filtered[
        filtered[
            "payment_probability"
        ]
        >=
        min_probability
    ]


    # --------------------------------------------------------
    # DISPLAY TABLE
    # --------------------------------------------------------

    st.caption(
        f"Showing {len(filtered):,} cases"
    )


    display_df = filtered[
        [
            "invoice_id",
            "customer_id",
            "invoice_amount",
            "days_overdue",
            "payment_probability",
            "diagnosis",
            "final_action",
            "policy_decision"
        ]
    ].copy()


    display_df[
        "invoice_amount"
    ] = display_df[
        "invoice_amount"
    ].map(
        lambda x:
            f"₹{x:,.0f}"
    )


    display_df[
        "payment_probability"
    ] = display_df[
        "payment_probability"
    ].map(
        lambda x:
            f"{x:.1%}"
    )


    display_df.columns = [
        "Invoice",
        "Customer",
        "Amount",
        "Days Overdue",
        "Payment Probability",
        "Diagnosis",
        "Final Action",
        "Policy"
    ]


    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# HUMAN REVIEW QUEUE
# ============================================================

elif page == "Human Review Queue":

    st.markdown(
        '<div class="section-title">Human Review Queue</div>',
        unsafe_allow_html=True
    )

    st.info(
        "CollectIQ deliberately routes uncertain, high-value and "
        "high-risk cases to humans."
    )

    # --------------------------------------------------------
    # REVIEW METRICS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "Cases Requiring Review",
            f"{human_count:,}",
            f"{human_rate:.1f}% of overdue portfolio"
        )

    with col2:
        human_revenue = human_review["invoice_amount"].sum()

        metric_card(
            "Revenue Protected",
            f"₹{human_revenue / 10_000_000:.2f} Cr",
            "Requires human judgment"
        )

    with col3:
        high_value_count = results[
            results["policy_flags"]
            .fillna("")
            .str.contains("HIGH_VALUE_INVOICE", na=False)
        ].shape[0]

        metric_card(
            "High-Value Cases",
            f"{high_value_count:,}",
            "Mandatory human approval"
        )

    # --------------------------------------------------------
    # WHY HUMAN REVIEW?
    # --------------------------------------------------------

    st.subheader("Why are humans needed?")

    review_reasons = {}

    for flags in human_review["policy_flags"].dropna():
        if not flags:
            continue

        for flag in str(flags).split("|"):
            if flag:
                review_reasons[flag] = (
                    review_reasons.get(flag, 0) + 1
                )

    if review_reasons:
        review_df = pd.DataFrame({"Cases": review_reasons})
        st.bar_chart(review_df)

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    st.subheader("Cases awaiting review")

    col1, col2, col3 = st.columns(3)

    with col1:
        review_search = st.text_input(
            "Search invoice or customer",
            placeholder="INV_002723 or CUST_01964",
            key="review_search"
        )

    with col2:
        review_diagnosis = st.multiselect(
            "Diagnosis",
            sorted(human_review["diagnosis"].dropna().unique()),
            key="review_diagnosis"
        )

    with col3:
        review_sort = st.selectbox(
            "Prioritize by",
            [
                "Highest invoice value",
                "Lowest payment probability",
                "Most overdue"
            ],
            key="review_sort"
        )

    queue = human_review.copy()

    if review_search.strip():
        term = review_search.strip()

        queue = queue[
            queue["invoice_id"].astype(str).str.contains(
                term, case=False, na=False
            )
            |
            queue["customer_id"].astype(str).str.contains(
                term, case=False, na=False
            )
        ]

    if review_diagnosis:
        queue = queue[
            queue["diagnosis"].isin(review_diagnosis)
        ]

    if review_sort == "Highest invoice value":
        queue = queue.sort_values(
            "invoice_amount", ascending=False
        )
    elif review_sort == "Lowest payment probability":
        queue = queue.sort_values(
            "payment_probability", ascending=True
        )
    else:
        queue = queue.sort_values(
            "days_overdue", ascending=False
        )

    st.caption(
        f"{len(queue):,} cases match the current filters."
    )

    if queue.empty:
        st.warning("No cases match the selected filters.")

    else:
        selected_review_invoice = st.selectbox(
            "Select a case to review",
            queue["invoice_id"].tolist(),
            key="selected_review_invoice"
        )

        review_row = queue[
            queue["invoice_id"] == selected_review_invoice
        ].iloc[0]

        st.divider()

        # ----------------------------------------------------
        # CASE SUMMARY
        # ----------------------------------------------------

        st.markdown(
            f"## {review_row['invoice_id']}"
        )

        st.caption(
            f"Customer: {review_row['customer_id']}"
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Invoice Amount",
                f"₹{review_row['invoice_amount']:,.2f}"
            )

        with col2:
            st.metric(
                "Days Overdue",
                f"{int(review_row['days_overdue'])}"
            )

        with col3:
            st.metric(
                "Payment Probability",
                f"{review_row['payment_probability']:.1%}"
            )

        with col4:
            st.metric(
                "Expected Recovery",
                f"₹{review_row['expected_recovery']:,.0f}"
            )

        # ----------------------------------------------------
        # AI DIAGNOSIS + POLICY
        # ----------------------------------------------------

        left, right = st.columns(2)

        with left:
            st.subheader("AI Diagnosis")

            st.markdown(
                f"### {review_row['diagnosis']}"
            )

            st.write(
                f"Confidence: "
                f"**{review_row['diagnosis_confidence']:.1%}**"
            )

            st.write(
                f"Recommended action: "
                f"**{review_row['recommended_action']}**"
            )

        with right:
            st.subheader("Why is this case in review?")

            flags = review_row["policy_flags"]

            if pd.notna(flags) and str(flags).strip():

                for flag in str(flags).split("|"):
                    if flag.strip():
                        st.warning(flag.strip())

                if "HIGH_VALUE_INVOICE" in str(flags):
                    st.write(
                        "The invoice value exceeds the configured "
                        "autonomy threshold."
                    )

                if "LOW_PAYMENT_PROBABILITY" in str(flags):
                    st.write(
                        "The model estimates a low likelihood of "
                        "payment."
                    )

                if "HIGH_RISK_ACTION" in str(flags):
                    st.write(
                        "The proposed action may materially affect "
                        "the customer relationship."
                    )

                if "LOW_DIAGNOSIS_CONFIDENCE" in str(flags):
                    st.write(
                        "The investigator is not confident enough "
                        "for autonomous action."
                    )

            else:
                st.success("No policy flags.")

        # ----------------------------------------------------
        # COMMUNICATION EVIDENCE
        # ----------------------------------------------------

        st.subheader("Customer Communication Evidence")

        evidence = communications[
            communications["invoice_id"] == selected_review_invoice
        ]

        if evidence.empty:

            st.info(
                "No communication records found for this invoice."
            )

        else:

            for _, communication in evidence.iterrows():

                channel = communication.get(
                    "channel", "UNKNOWN"
                )

                timestamp = communication.get(
                    "timestamp", ""
                )

                message = communication.get(
                    "message", ""
                )

                intent = communication.get(
                    "synthetic_intent", ""
                )

                st.markdown(
                    f"**{channel}** · {timestamp}"
                )

                if intent:
                    st.caption(
                        f"Detected intent: {intent}"
                    )

                st.markdown(
                    f"> {message}"
                )

        # ----------------------------------------------------
        # AI RECOMMENDATION
        # ----------------------------------------------------

        st.subheader("AI Recommendation")

        st.markdown(
            f"### {review_row['recommended_action']}"
        )

        st.write(
            "The recommendation combines the payment prediction, "
            "customer history and communication evidence."
        )

        # ----------------------------------------------------
        # HUMAN DECISION
        # ----------------------------------------------------

        st.subheader("Human Decision")

        state_key = f"review_status_{selected_review_invoice}"

        current_status = st.session_state.get(
            state_key, "PENDING"
        )

        if current_status == "APPROVED":

            st.success(
                f"Approved: {review_row['recommended_action']}"
            )

        elif current_status == "KEPT_FOR_REVIEW":

            st.info(
                "Case kept in the review queue."
            )

        else:

            col1, col2 = st.columns(2)

            with col1:
                if st.button(
                    "✅ Approve Recommended Action",
                    type="primary",
                    use_container_width=True,
                    key=f"approve_{selected_review_invoice}"
                ):
                    st.session_state[state_key] = "APPROVED"
                    st.rerun()

            with col2:
                if st.button(
                    "⏸ Keep for Review",
                    use_container_width=True,
                    key=f"keep_{selected_review_invoice}"
                ):
                    st.session_state[state_key] = "KEPT_FOR_REVIEW"
                    st.rerun()

        st.caption(
            "Prototype: approval is stored in the current Streamlit "
            "session and does not execute a real financial transaction."
        )


# ============================================================
# AI INVESTIGATION
# ============================================================

elif page == "AI Investigation":

    st.markdown(
        '<div class="section-title">'
        'AI Investigation'
        '</div>',
        unsafe_allow_html=True
    )


    st.caption(
        "Select an invoice to inspect the reasoning, "
        "evidence and policy decision."
    )


    invoice_ids = results[
        "invoice_id"
    ].tolist()


    selected_invoice = st.selectbox(
        "Select invoice",
        invoice_ids
    )


    selected = results[
        results[
            "invoice_id"
        ]
        ==
        selected_invoice
    ]


    if selected.empty:

        st.warning(
            "Invoice not found."
        )

        st.stop()


    row = selected.iloc[0]


    # --------------------------------------------------------
    # INVOICE HEADER
    # --------------------------------------------------------

    st.divider()


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Invoice Amount",
            f"₹{row['invoice_amount']:,.2f}"
        )


    with col2:

        st.metric(
            "Days Overdue",
            f"{int(row['days_overdue'])} days"
        )


    with col3:

        st.metric(
            "Payment Probability",
            f"{row['payment_probability']:.1%}"
        )


    with col4:

        st.metric(
            "Expected Recovery",
            f"₹{row['expected_recovery']:,.0f}"
        )


    # --------------------------------------------------------
    # DIAGNOSIS
    # --------------------------------------------------------

    st.subheader(
        "AI Diagnosis"
    )


    col1, col2 = st.columns(2)


    with col1:

        st.markdown(
            f"### {row['diagnosis']}"
        )

        st.write(
            f"Confidence: "
            f"**{row['diagnosis_confidence']:.1%}**"
        )


    with col2:

        st.markdown(
            "### Recommended Action"
        )

        st.write(
            f"**{row['recommended_action']}**"
        )


    # --------------------------------------------------------
    # COMMUNICATION EVIDENCE
    # --------------------------------------------------------

    st.subheader(
        "Customer Communication Evidence"
    )


    evidence = communications[
        communications[
            "invoice_id"
        ]
        ==
        selected_invoice
    ]


    if evidence.empty:

        st.info(
            "No communication records found "
            "for this invoice."
        )

    else:

        for _, communication in evidence.iterrows():

            channel = communication.get(
                "channel",
                "UNKNOWN"
            )

            message = communication.get(
                "message",
                ""
            )

            timestamp = communication.get(
                "timestamp",
                ""
            )

            st.markdown(
                f"""
                **{channel}** · {timestamp}

                > {message}
                """
            )


    # --------------------------------------------------------
    # POLICY DECISION
    # --------------------------------------------------------

    st.subheader(
        "Policy Decision"
    )


    policy = row[
        "policy_decision"
    ]


    if policy == "AUTO_APPROVED":

        st.success(
            f"🟢 AUTO-APPROVED — "
            f"{row['final_action']}"
        )

    else:

        st.error(
            "🔴 HUMAN REVIEW REQUIRED"
        )


    # --------------------------------------------------------
    # POLICY FLAGS
    # --------------------------------------------------------

    flags = row[
        "policy_flags"
    ]


    if (
        pd.notna(flags)
        and
        str(flags).strip()
    ):

        st.warning(
            f"Policy flags: {flags}"
        )

    else:

        st.success(
            "No policy violations detected."
        )


    # --------------------------------------------------------
    # EXPLANATION
    # --------------------------------------------------------

    st.subheader(
        "Decision Summary"
    )


    st.write(
        f"""
        CollectIQ estimates a **{row['payment_probability']:.1%}**
        probability of payment.

        The AI investigation classified this case as
        **{row['diagnosis']}** with
        **{row['diagnosis_confidence']:.1%} confidence**.

        The recommended next action is
        **{row['recommended_action']}**.

        The policy engine therefore classified the case as
        **{row['policy_decision']}**.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "CollectIQ • AI-powered B2B collections • "
    "Bounded autonomy with human oversight"
)