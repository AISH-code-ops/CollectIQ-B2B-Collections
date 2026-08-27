import pandas as pd
import os


DATA_DIR = "data"


FILES = [
    "customers.csv",
    "invoices.csv",
    "communications.csv",
    "recovery_outcomes.csv"
]


print("=" * 70)
print("COLLECTIQ DATA SCHEMA INSPECTION")
print("=" * 70)


for filename in FILES:

    path = os.path.join(
        DATA_DIR,
        filename
    )

    print()
    print("=" * 70)
    print(filename.upper())
    print("=" * 70)

    if not os.path.exists(path):

        print(
            f"ERROR: {path} not found"
        )

        continue


    df = pd.read_csv(path)


    print()
    print("Rows:", len(df))

    print()
    print("Columns:")

    for column in df.columns:

        print(
            f"  - {column}"
        )


    print()
    print("Data types:")

    for column, dtype in df.dtypes.items():

        print(
            f"  - {column}: {dtype}"
        )


    print()
    print("First 2 records:")

    print(
        df.head(2).to_string(
            index=False
        )
    )


print()
print("=" * 70)
print("SCHEMA INSPECTION COMPLETE")
print("=" * 70)