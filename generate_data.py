import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# ============================================================
# COLLECTIQ
# Synthetic B2B Receivables Dataset Generator
# ============================================================

# Reproducibility
random.seed(42)
np.random.seed(42)


# ============================================================
# CONFIGURATION
# ============================================================

NUM_CUSTOMERS = 2000
NUM_INVOICES = 10000

OUTPUT_DIR = "data"

TODAY = datetime(2026, 8, 26)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def choose_payment_terms():
    """
    Typical B2B payment terms.
    30-day terms are intentionally most common.
    """

    return random.choices(
        [15, 30, 45, 60],
        weights=[10, 55, 20, 15],
        k=1
    )[0]


def clamp(value, minimum, maximum):
    return max(
        minimum,
        min(value, maximum)
    )


# ============================================================
# 1. CUSTOMER DATA
# ============================================================

industries = [
    "Technology",
    "Healthcare",
    "Manufacturing",
    "Retail",
    "Logistics",
    "Education",
    "Finance",
    "Hospitality",
    "Consulting",
    "Media"
]

customer_types = [
    "Startup",
    "SME",
    "Mid-Market",
    "Enterprise"
]


customer_rows = []


for i in range(NUM_CUSTOMERS):

    customer_id = f"CUST_{i + 1:05d}"

    industry = random.choice(
        industries
    )

    customer_type = random.choice(
        customer_types
    )


    # --------------------------------------------------------
    # Base invoice size
    # --------------------------------------------------------

    if customer_type == "Startup":

        base_amount = random.randint(
            10000,
            100000
        )

    elif customer_type == "SME":

        base_amount = random.randint(
            25000,
            250000
        )

    elif customer_type == "Mid-Market":

        base_amount = random.randint(
            100000,
            750000
        )

    else:

        base_amount = random.randint(
            250000,
            2000000
        )


    # --------------------------------------------------------
    # Hidden behavioral characteristic.
    #
    # This is used ONLY to generate synthetic outcomes.
    #
    # Later, our ML model should NOT directly use this field.
    # Instead, it will learn from observable historical
    # behavior such as paid ratio, disputes and delay history.
    # --------------------------------------------------------

    payment_reliability = np.clip(
        np.random.normal(
            0.75,
            0.14
        ),
        0.25,
        0.98
    )


    # Historical payment delay.

    average_payment_delay = max(
        1,
        int(
            np.random.normal(
                10,
                6
            )
        )
    )


    # Historical dispute frequency.

    previous_disputes = np.random.poisson(
        0.7
    )


    customer_rows.append({

        "customer_id":
            customer_id,

        "industry":
            industry,

        "customer_type":
            customer_type,

        "base_invoice_amount":
            base_amount,

        # Simulation variable.
        # Do NOT use directly in ML training.
        "payment_reliability":
            round(
                float(payment_reliability),
                3
            ),

        "average_payment_delay":
            average_payment_delay,

        "previous_dispute_count":
            int(previous_disputes)
    })


customers_df = pd.DataFrame(
    customer_rows
)


# ============================================================
# 2. INVOICE DATA
# ============================================================

invoice_rows = []


# ------------------------------------------------------------
# We explicitly control invoice age.
#
# 18% are CURRENT.
# 82% have already reached their due date.
#
# Among the past-due invoices, payment behavior determines
# whether they are PAID or OVERDUE.
# ------------------------------------------------------------

overdue_age_buckets = [
    (1, 7),
    (8, 15),
    (16, 30),
    (31, 60),
    (61, 90),
    (91, 180)
]

overdue_age_weights = [
    0.12,
    0.15,
    0.20,
    0.25,
    0.18,
    0.10
]


for i in range(NUM_INVOICES):

    invoice_id = f"INV_{i + 1:06d}"


    # --------------------------------------------------------
    # Select customer
    # --------------------------------------------------------

    customer = customers_df.iloc[
        random.randint(
            0,
            len(customers_df) - 1
        )
    ]


    customer_id = customer[
        "customer_id"
    ]


    # --------------------------------------------------------
    # Payment terms
    # --------------------------------------------------------

    payment_terms = choose_payment_terms()


    # --------------------------------------------------------
    # Decide whether this invoice is CURRENT or past due.
    # --------------------------------------------------------

    is_current = (
        random.random() < 0.18
    )


    if is_current:

        # Invoice was issued recently enough that its due
        # date has not arrived yet.

        days_until_due = random.randint(
            1,
            payment_terms
        )

        due_date = TODAY + timedelta(
            days=days_until_due
        )

        invoice_date = (
            due_date
            - timedelta(
                days=payment_terms
            )
        )

        days_overdue = 0

        invoice_status = "CURRENT"


    else:

        # ----------------------------------------------------
        # Generate a controlled overdue age.
        # ----------------------------------------------------

        bucket = random.choices(
            overdue_age_buckets,
            weights=overdue_age_weights,
            k=1
        )[0]

        days_overdue = random.randint(
            bucket[0],
            bucket[1]
        )

        due_date = TODAY - timedelta(
            days=days_overdue
        )

        invoice_date = (
            due_date
            - timedelta(
                days=payment_terms
            )
        )


        # ----------------------------------------------------
        # Generate historical customer features.
        #
        # These are the kinds of things CollectIQ could
        # legitimately know when making a prediction.
        # ----------------------------------------------------

        previous_invoice_count = random.randint(
            5,
            30
        )

        historical_paid_ratio = np.clip(
            np.random.normal(
                customer[
                    "payment_reliability"
                ],
                0.08
            ),
            0.20,
            1.00
        )

        previous_paid_count = int(
            round(
                previous_invoice_count
                * historical_paid_ratio
            )
        )

        historical_paid_ratio = (
            previous_paid_count
            / previous_invoice_count
        )


        # ----------------------------------------------------
        # Probability that this invoice has already been paid.
        #
        # Better customers:
        #     higher payment probability
        #
        # Older overdue invoices:
        #     lower payment probability
        #
        # This creates a meaningful relationship for ML.
        # ----------------------------------------------------

        age_factor = min(
            days_overdue / 90,
            1.0
        )

        payment_probability = (

            0.25

            + (
                0.50
                * customer[
                    "payment_reliability"
                ]
            )

            - (
                0.10
                * age_factor
            )
        )


        payment_probability = clamp(
            payment_probability,
            0.25,
            0.85
        )


        if random.random() < payment_probability:

            invoice_status = "PAID"

        else:

            invoice_status = "OVERDUE"


    # --------------------------------------------------------
    # Current invoices don't have historical features generated
    # from this invoice, but they can still have customer
    # history.
    # --------------------------------------------------------

    if is_current:

        previous_invoice_count = random.randint(
            5,
            30
        )

        historical_paid_ratio = np.clip(
            np.random.normal(
                customer[
                    "payment_reliability"
                ],
                0.08
            ),
            0.20,
            1.00
        )

        previous_paid_count = int(
            round(
                previous_invoice_count
                * historical_paid_ratio
            )
        )

        historical_paid_ratio = (
            previous_paid_count
            / previous_invoice_count
        )


    # --------------------------------------------------------
    # Invoice amount
    # --------------------------------------------------------

    variation = np.random.uniform(
        0.60,
        1.50
    )

    invoice_amount = round(
        customer[
            "base_invoice_amount"
        ]
        * variation,
        2
    )


    # --------------------------------------------------------
    # PO matching
    #
    # Around 10% intentionally contain PO mismatch.
    # --------------------------------------------------------

    po_match = (
        random.random() > 0.10
    )


    # --------------------------------------------------------
    # Record invoice
    # --------------------------------------------------------

    invoice_rows.append({

        "invoice_id":
            invoice_id,

        "customer_id":
            customer_id,

        "invoice_amount":
            invoice_amount,

        "invoice_date":
            invoice_date.strftime(
                "%Y-%m-%d"
            ),

        "due_date":
            due_date.strftime(
                "%Y-%m-%d"
            ),

        "days_overdue":
            days_overdue,

        "payment_terms_days":
            payment_terms,

        "industry":
            customer["industry"],

        "customer_type":
            customer["customer_type"],

        "previous_invoice_count":
            previous_invoice_count,

        "previous_paid_count":
            previous_paid_count,

        # Observable historical feature.
        "historical_paid_ratio":
            round(
                historical_paid_ratio,
                3
            ),

        "average_payment_delay":
            customer[
                "average_payment_delay"
            ],

        "previous_dispute_count":
            customer[
                "previous_dispute_count"
            ],

        "po_match":
            po_match,

        "invoice_status":
            invoice_status
    })


invoices_df = pd.DataFrame(
    invoice_rows
)


# ============================================================
# 3. COMMUNICATION DATA
# ============================================================

communications = []


communication_templates = {

    "PAYMENT_DELAY": [

        "We are processing the payment and expect to complete it shortly.",

        "The payment is still pending with our finance department.",

        "We will process this invoice soon.",

        "Apologies for the delay. The payment is being processed."
    ],


    "CASH_FLOW_ISSUE": [

        "We are currently facing a cash flow issue and need some additional time.",

        "Can we get some additional time to complete this payment?",

        "We are waiting for incoming funds before clearing this invoice.",

        "Our payment cycle is delayed this month."
    ],


    "PO_MISMATCH": [

        "The invoice amount does not match the purchase order.",

        "There appears to be an issue with the PO number.",

        "Please check the invoice against the purchase order.",

        "The PO amount and invoice amount are different."
    ],


    "ADMINISTRATIVE_DELAY": [

        "The invoice is waiting for internal approval.",

        "Our accounts team is still processing the invoice.",

        "The invoice requires internal approval before payment.",

        "The payment is pending internal verification."
    ],


    "PROMISE_TO_PAY": [

        "We will make the payment by Friday.",

        "You can expect the payment next week.",

        "We will clear the outstanding amount on Monday.",

        "The payment will be processed by the end of the week."
    ]
}


communication_id = 1


# Only generate substantial communication history for
# invoices that are relevant to collections.

relevant_invoices = invoices_df[
    invoices_df["invoice_status"].isin([
        "OVERDUE",
        "PAID"
    ])
]


for _, invoice in relevant_invoices.iterrows():

    # Around 65% of relevant invoices have communication
    # history.

    if random.random() > 0.65:
        continue


    invoice_id = invoice[
        "invoice_id"
    ]

    customer_id = invoice[
        "customer_id"
    ]


    number_of_messages = random.randint(
        1,
        3
    )


    # --------------------------------------------------------
    # Determine likely communication intent.
    # --------------------------------------------------------

    if not invoice["po_match"]:

        communication_type = "PO_MISMATCH"

    elif (
        invoice["days_overdue"] > 30
        and random.random() < 0.25
    ):

        communication_type = "CASH_FLOW_ISSUE"

    elif (
        invoice["days_overdue"] > 15
        and random.random() < 0.25
    ):

        communication_type = "ADMINISTRATIVE_DELAY"

    elif (
        invoice["days_overdue"] > 0
        and random.random() < 0.20
    ):

        communication_type = "PROMISE_TO_PAY"

    else:

        communication_type = "PAYMENT_DELAY"


    for _ in range(number_of_messages):

        if invoice["days_overdue"] > 0:

            max_days_back = max(
                1,
                invoice["days_overdue"]
            )

        else:

            max_days_back = 30


        communication_date = (
            TODAY
            - timedelta(
                days=random.randint(
                    1,
                    max_days_back
                )
            )
        )


        message = random.choice(
            communication_templates[
                communication_type
            ]
        )


        communications.append({

            "communication_id":
                f"COMM_{communication_id:06d}",

            "invoice_id":
                invoice_id,

            "customer_id":
                customer_id,

            "timestamp":
                communication_date.strftime(
                    "%Y-%m-%d"
                ),

            "channel":
                random.choice([
                    "EMAIL",
                    "PHONE",
                    "WHATSAPP"
                ]),

            "message":
                message,

            # Ground truth for evaluation.
            # The AI will NOT receive this field.
            "synthetic_intent":
                communication_type
        })


        communication_id += 1


communications_df = pd.DataFrame(
    communications
)


# ============================================================
# 4. RECOVERY OUTCOMES
# ============================================================

outcome_rows = []


overdue_invoices = invoices_df[
    invoices_df[
        "invoice_status"
    ] == "OVERDUE"
]


for _, invoice in overdue_invoices.iterrows():

    invoice_id = invoice[
        "invoice_id"
    ]

    amount = invoice[
        "invoice_amount"
    ]

    days_overdue = invoice[
        "days_overdue"
    ]


    # --------------------------------------------------------
    # BASELINE ACTION
    #
    # This represents a simple rule-based system.
    # Later, CollectIQ will compete against this baseline.
    # --------------------------------------------------------

    if not invoice["po_match"]:

        action = "ESCALATE"

    elif days_overdue <= 15:

        action = "SEND_REMINDER"

    elif days_overdue <= 30:

        action = random.choices(
            [
                "SEND_REMINDER",
                "TRACK_PROMISE"
            ],
            weights=[
                70,
                30
            ],
            k=1
        )[0]

    else:

        action = random.choices(
            [
                "ESCALATE",
                "TRACK_PROMISE",
                "SEND_PAYMENT_LINK"
            ],
            weights=[
                40,
                35,
                25
            ],
            k=1
        )[0]


    # --------------------------------------------------------
    # RECOVERY PROBABILITY
    #
    # Based on:
    # - historical customer reliability
    # - invoice age
    #
    # Again, this is used to generate synthetic ground truth.
    # --------------------------------------------------------

    customer = customers_df[
        customers_df[
            "customer_id"
        ] == invoice[
            "customer_id"
        ]
    ].iloc[0]


    reliability = customer[
        "payment_reliability"
    ]


    age_factor = min(
        days_overdue / 120,
        1.0
    )


    recovery_probability = (

        0.10

        + (
            0.75
            * reliability
        )

        - (
            0.35
            * age_factor
        )
    )


    # PO disputes make immediate payment less likely.
    if not invoice["po_match"]:

        recovery_probability -= 0.10


    recovery_probability = clamp(
        recovery_probability,
        0.05,
        0.90
    )


    payment_received = (
        random.random()
        < recovery_probability
    )


    if payment_received:

        recovered_amount = amount

        recovery_time_hours = round(
            random.uniform(
                4,
                240
            ),
            2
        )

    else:

        recovered_amount = 0

        recovery_time_hours = None


    # --------------------------------------------------------
    # PROMISE TO PAY
    # --------------------------------------------------------

    promise_created = (
        action == "TRACK_PROMISE"
    )


    if promise_created:

        # Promise fulfillment depends on customer reliability
        # and how old the invoice is.

        promise_fulfillment_probability = (

            0.25

            + (
                0.65
                * reliability
            )

            - (
                0.20
                * age_factor
            )
        )


        promise_fulfillment_probability = clamp(
            promise_fulfillment_probability,
            0.15,
            0.90
        )


        promise_fulfilled = (
            payment_received
            and random.random()
            < promise_fulfillment_probability
        )

        # If the customer actually paid but the promise
        # was not fulfilled according to the simulated
        # promise timeline, treat it as fulfilled only
        # when the generated promise is honored.

        if promise_fulfilled:

            recovered_amount = amount

    else:

        promise_fulfilled = False


    outcome_rows.append({

        "invoice_id":
            invoice_id,

        "action_taken":
            action,

        "action_date":
            TODAY.strftime(
                "%Y-%m-%d"
            ),

        "payment_received":
            payment_received,

        "recovered_amount":
            recovered_amount,

        "recovery_time_hours":
            recovery_time_hours,

        "promise_created":
            promise_created,

        "promise_fulfilled":
            promise_fulfilled
    })


outcomes_df = pd.DataFrame(
    outcome_rows
)


# ============================================================
# 5. SAVE DATASETS
# ============================================================

customers_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "customers.csv"
    ),
    index=False
)

invoices_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "invoices.csv"
    ),
    index=False
)

communications_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "communications.csv"
    ),
    index=False
)

outcomes_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "recovery_outcomes.csv"
    ),
    index=False
)


# ============================================================
# 6. SUMMARY
# ============================================================

print()
print("=" * 70)
print("              COLLECTIQ DATA GENERATED")
print("=" * 70)


# ------------------------------------------------------------
# Dataset sizes
# ------------------------------------------------------------

print()
print("DATASET SIZE")
print("-" * 70)

print(
    f"Customers:       {len(customers_df):,}"
)

print(
    f"Invoices:        {len(invoices_df):,}"
)

print(
    f"Communications:  {len(communications_df):,}"
)

print(
    f"Outcomes:        {len(outcomes_df):,}"
)


# ------------------------------------------------------------
# Invoice status
# ------------------------------------------------------------

print()
print("INVOICE STATUS")
print("-" * 70)

status_counts = (
    invoices_df[
        "invoice_status"
    ].value_counts()
)


for status in [
    "CURRENT",
    "PAID",
    "OVERDUE"
]:

    count = status_counts.get(
        status,
        0
    )

    percentage = (
        count
        / len(invoices_df)
        * 100
    )

    print(
        f"{status:<10}"
        f"{count:>7,}"
        f"  ({percentage:>5.2f}%)"
    )


# ------------------------------------------------------------
# Revenue
# ------------------------------------------------------------

print()
print("REVENUE")
print("-" * 70)


total_invoice_value = (
    invoices_df[
        "invoice_amount"
    ].sum()
)


overdue_value = (
    invoices_df.loc[
        invoices_df[
            "invoice_status"
        ] == "OVERDUE",
        "invoice_amount"
    ].sum()
)


recovered_value = (
    outcomes_df[
        "recovered_amount"
    ].sum()
)


print(
    f"Total Invoice Value: "
    f"₹{total_invoice_value:,.2f}"
)

print(
    f"Overdue Invoice Value: "
    f"₹{overdue_value:,.2f}"
)

print(
    f"Recovered Revenue: "
    f"₹{recovered_value:,.2f}"
)


# ------------------------------------------------------------
# Baseline recovery rate
# ------------------------------------------------------------

if overdue_value > 0:

    baseline_recovery_rate = (
        recovered_value
        / overdue_value
        * 100
    )

else:

    baseline_recovery_rate = 0


print(
    f"Baseline Recovery Rate: "
    f"{baseline_recovery_rate:.2f}%"
)


# ------------------------------------------------------------
# Promise-to-pay
# ------------------------------------------------------------

print()
print("PROMISE-TO-PAY")
print("-" * 70)


promise_created = outcomes_df[
    "promise_created"
].sum()


promise_fulfilled = outcomes_df[
    "promise_fulfilled"
].sum()


print(
    f"Promises Created:   "
    f"{promise_created:,}"
)

print(
    f"Promises Fulfilled: "
    f"{promise_fulfilled:,}"
)


if promise_created > 0:

    promise_rate = (
        promise_fulfilled
        / promise_created
        * 100
    )

else:

    promise_rate = 0


print(
    f"Promise Fulfillment Rate: "
    f"{promise_rate:.2f}%"
)


# ------------------------------------------------------------
# Communication intents
# ------------------------------------------------------------

print()
print("COMMUNICATION INTENTS")
print("-" * 70)


if len(communications_df) > 0:

    intent_counts = (
        communications_df[
            "synthetic_intent"
        ]
        .value_counts()
    )

    for intent, count in intent_counts.items():

        print(
            f"{intent:<25}"
            f"{count:>7,}"
        )


# ------------------------------------------------------------
# Recovery actions
# ------------------------------------------------------------

print()
print("BASELINE RECOVERY ACTIONS")
print("-" * 70)


action_counts = (
    outcomes_df[
        "action_taken"
    ].value_counts()
)


for action, count in action_counts.items():

    print(
        f"{action:<22}"
        f"{count:>7,}"
    )


# ------------------------------------------------------------
# Overdue age distribution
# ------------------------------------------------------------

print()
print("OVERDUE AGE DISTRIBUTION")
print("-" * 70)


overdue_only = invoices_df[
    invoices_df[
        "invoice_status"
    ] == "OVERDUE"
]


age_bins = [
    0,
    7,
    15,
    30,
    60,
    90,
    180
]


age_labels = [
    "1-7",
    "8-15",
    "16-30",
    "31-60",
    "61-90",
    "91-180"
]


age_distribution = pd.cut(
    overdue_only[
        "days_overdue"
    ],
    bins=age_bins,
    labels=age_labels
).value_counts().sort_index()


for bucket, count in age_distribution.items():

    print(
        f"{str(bucket):<10}"
        f"{count:>7,}"
    )


# ------------------------------------------------------------
# Output files
# ------------------------------------------------------------

print()
print("OUTPUT FILES")
print("-" * 70)

print(
    "data/customers.csv"
)

print(
    "data/invoices.csv"
)

print(
    "data/communications.csv"
)

print(
    "data/recovery_outcomes.csv"
)


print()
print("=" * 70)
print("              GENERATION COMPLETE")
print("=" * 70)
print()