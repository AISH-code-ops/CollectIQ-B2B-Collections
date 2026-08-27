import pandas as pd
import numpy as np


# ============================================================
# COLLECTIQ
# Dataset Inspection & Quality Check
# ============================================================

DATA_DIR = "data"


# ============================================================
# 1. LOAD DATA
# ============================================================

customers = pd.read_csv(
    f"{DATA_DIR}/customers.csv"
)

invoices = pd.read_csv(
    f"{DATA_DIR}/invoices.csv"
)

communications = pd.read_csv(
    f"{DATA_DIR}/communications.csv"
)

outcomes = pd.read_csv(
    f"{DATA_DIR}/recovery_outcomes.csv"
)


print("\n" + "=" * 70)
print("                 COLLECTIQ DATA INSPECTION")
print("=" * 70)


# ============================================================
# 2. DATASET SIZES
# ============================================================

print("\nDATASET SIZES")
print("-" * 70)

print(f"Customers:       {len(customers):,}")
print(f"Invoices:        {len(invoices):,}")
print(f"Communications:  {len(communications):,}")
print(f"Outcomes:        {len(outcomes):,}")


# ============================================================
# 3. MISSING VALUES
# ============================================================

print("\nMISSING VALUES")
print("-" * 70)

for name, df in [
    ("Customers", customers),
    ("Invoices", invoices),
    ("Communications", communications),
    ("Outcomes", outcomes)
]:

    missing = df.isnull().sum()

    missing = missing[
        missing > 0
    ]

    print(f"\n{name}:")

    if len(missing) == 0:

        print("  No missing values")

    else:

        print(missing)


# ============================================================
# 4. INVOICE STATUS DISTRIBUTION
# ============================================================

print("\nINVOICE STATUS DISTRIBUTION")
print("-" * 70)

status_counts = (
    invoices["invoice_status"]
    .value_counts()
)

status_percentages = (
    invoices["invoice_status"]
    .value_counts(
        normalize=True
    )
    * 100
)

for status in status_counts.index:

    print(
        f"{status:<10} "
        f"{status_counts[status]:>6,} "
        f"({status_percentages[status]:.2f}%)"
    )


# ============================================================
# 5. REVENUE BY STATUS
# ============================================================

print("\nREVENUE BY INVOICE STATUS")
print("-" * 70)

revenue_by_status = (
    invoices
    .groupby("invoice_status")[
        "invoice_amount"
    ]
    .agg([
        "count",
        "sum",
        "mean"
    ])
)

for status, row in revenue_by_status.iterrows():

    print(
        f"\n{status}"
    )

    print(
        f"  Count:       {int(row['count']):,}"
    )

    print(
        f"  Total value: ₹{row['sum']:,.2f}"
    )

    print(
        f"  Average:     ₹{row['mean']:,.2f}"
    )


# ============================================================
# 6. DAYS OVERDUE
# ============================================================

print("\nDAYS OVERDUE")
print("-" * 70)

overdue = invoices[
    invoices["invoice_status"] == "OVERDUE"
]

if len(overdue) > 0:

    print(
        f"Average:  "
        f"{overdue['days_overdue'].mean():.2f} days"
    )

    print(
        f"Median:   "
        f"{overdue['days_overdue'].median():.2f} days"
    )

    print(
        f"Minimum:  "
        f"{overdue['days_overdue'].min()} days"
    )

    print(
        f"Maximum:  "
        f"{overdue['days_overdue'].max()} days"
    )


# ============================================================
# 7. CUSTOMER PAYMENT RELIABILITY
# ============================================================

print("\nCUSTOMER PAYMENT RELIABILITY")
print("-" * 70)

print(
    customers[
        "payment_reliability"
    ].describe()
)


# ============================================================
# 8. PAYMENT RELIABILITY VS OVERDUE RATE
# ============================================================

print("\nPAYMENT RELIABILITY VS OVERDUE RATE")
print("-" * 70)

merged = invoices.merge(
    customers[
        [
            "customer_id",
            "payment_reliability"
        ]
    ],
    on="customer_id",
    how="left"
)

merged["is_overdue"] = (
    merged["invoice_status"]
    == "OVERDUE"
).astype(int)

merged["reliability_group"] = pd.cut(
    merged["payment_reliability"],
    bins=[
        0,
        0.50,
        0.65,
        0.80,
        1.00
    ],
    labels=[
        "Low",
        "Medium-Low",
        "Medium-High",
        "High"
    ]
)

reliability_analysis = (
    merged
    .groupby(
        "reliability_group",
        observed=True
    )
    .agg(
        invoice_count=(
            "invoice_id",
            "count"
        ),
        overdue_rate=(
            "is_overdue",
            "mean"
        ),
        avg_invoice=(
            "invoice_amount",
            "mean"
        )
    )
)

reliability_analysis[
    "overdue_rate"
] *= 100

print(
    reliability_analysis.round(2)
)


# ============================================================
# 9. DAYS OVERDUE VS RECOVERY
# ============================================================

print("\nDAYS OVERDUE VS RECOVERY")
print("-" * 70)

overdue_outcomes = overdue.merge(
    outcomes[
        [
            "invoice_id",
            "payment_received",
            "recovered_amount"
        ]
    ],
    on="invoice_id",
    how="left"
)

overdue_outcomes["recovered"] = (
    overdue_outcomes[
        "payment_received"
    ]
    .fillna(False)
    .astype(int)
)

overdue_outcomes["overdue_bucket"] = pd.cut(
    overdue_outcomes["days_overdue"],
    bins=[
        0,
        7,
        15,
        30,
        60,
        90,
        np.inf
    ],
    labels=[
        "1-7",
        "8-15",
        "16-30",
        "31-60",
        "61-90",
        "90+"
    ]
)

recovery_by_age = (
    overdue_outcomes
    .groupby(
        "overdue_bucket",
        observed=True
    )
    .agg(
        invoices=(
            "invoice_id",
            "count"
        ),
        recovery_rate=(
            "recovered",
            "mean"
        ),
        revenue_at_risk=(
            "invoice_amount",
            "sum"
        ),
        revenue_recovered=(
            "recovered_amount",
            "sum"
        )
    )
)

recovery_by_age[
    "recovery_rate"
] *= 100

print(
    recovery_by_age.round(2)
)


# ============================================================
# 10. PO MISMATCH ANALYSIS
# ============================================================

print("\nPO MISMATCH ANALYSIS")
print("-" * 70)

po_analysis = (
    invoices
    .groupby("po_match")
    .agg(
        invoices=(
            "invoice_id",
            "count"
        ),
        overdue_rate=(
            "invoice_status",
            lambda x:
                (x == "OVERDUE").mean()
        ),
        avg_amount=(
            "invoice_amount",
            "mean"
        )
    )
)

po_analysis[
    "overdue_rate"
] *= 100

print(
    po_analysis.round(2)
)


# ============================================================
# 11. COMMUNICATION INTENTS
# ============================================================

print("\nCOMMUNICATION INTENTS")
print("-" * 70)

intent_counts = (
    communications[
        "synthetic_intent"
    ]
    .value_counts()
)

print(
    intent_counts
)


# ============================================================
# 12. ACTION DISTRIBUTION
# ============================================================

print("\nRECOVERY ACTION DISTRIBUTION")
print("-" * 70)

action_counts = (
    outcomes[
        "action_taken"
    ]
    .value_counts()
)

print(
    action_counts
)


# ============================================================
# 13. PROMISE ANALYSIS
# ============================================================

print("\nPROMISE ANALYSIS")
print("-" * 70)

promise_created = (
    outcomes[
        "promise_created"
    ].sum()
)

promise_fulfilled = (
    outcomes[
        "promise_fulfilled"
    ].sum()
)

print(
    f"Promises created:   {promise_created:,}"
)

print(
    f"Promises fulfilled: {promise_fulfilled:,}"
)

if promise_created > 0:

    print(
        f"Fulfillment rate:   "
        f"{promise_fulfilled / promise_created * 100:.2f}%"
    )


# ============================================================
# 14. DUPLICATE CHECK
# ============================================================

print("\nDUPLICATE CHECK")
print("-" * 70)

print(
    f"Duplicate invoices: "
    f"{invoices['invoice_id'].duplicated().sum()}"
)

print(
    f"Duplicate customers: "
    f"{customers['customer_id'].duplicated().sum()}"
)

print(
    f"Duplicate communications: "
    f"{communications['communication_id'].duplicated().sum()}"
)


# ============================================================
# 15. BASIC SANITY CHECKS
# ============================================================

print("\nSANITY CHECKS")
print("-" * 70)

checks = {

    "10,000 invoices":
        len(invoices) == 10000,

    "2,000 customers":
        len(customers) == 2000,

    "No negative invoice amounts":
        (invoices["invoice_amount"] >= 0).all(),

    "Overdue invoices have days > 0":
        (
            invoices.loc[
                invoices["invoice_status"] == "OVERDUE",
                "days_overdue"
            ] > 0
        ).all(),

    "Current invoices have zero overdue days":
        (
            invoices.loc[
                invoices["invoice_status"] == "CURRENT",
                "days_overdue"
            ] == 0
        ).all(),

    "No duplicate invoice IDs":
        not invoices["invoice_id"].duplicated().any()
}


for check, result in checks.items():

    if result:

        print(
            f"[PASS] {check}"
        )

    else:

        print(
            f"[FAIL] {check}"
        )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("              INSPECTION COMPLETE")
print("=" * 70)