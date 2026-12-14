# PART 1: IMPORTS
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys


# PART 2: READ CSV
def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# PART 3: CLEAN CUSTOMER DATA

def clean_customers(raw):
    df = raw.copy()

    # R1: Remove spaces from all values
    for col in df.columns:
        df[col] = df[col].str.strip()

    # R2: Convert plan and area_type to Title Case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly_fee to whole numbers
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Convert churned Yes/No into 1/0
    df["churned"] = df["churned"].str.lower()
    df = df[df["churned"].isin(["yes", "no"])].copy()
    df["churned"] = df["churned"].map({"yes": 1, "no": 0})

    # R5: Remove duplicate customer IDs
    df = df.drop_duplicates(subset="customer_id", keep="first")

    # R6: Convert tenure to integer and remove invalid rows
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[df["tenure_months"] >= 1].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert average speed to numeric
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert count columns to integers
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in count_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(int)

    return df[raw.columns].reset_index(drop=True)


# PART 4: CALCULATE CHURN RATE
def churn_rate_by(df, column):
    result = df.groupby(column)["churned"].mean() * 100
    return result.round(1).sort_index()



# PART 5: MAIN FUNCTION
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    # Read customer data
    path = argv[0] if argv else "data/customers.csv"
    raw = load_raw(path)

    # Clean customer data
    clean = clean_customers(raw)

    # Create output folder
    os.makedirs("out", exist_ok=True)

    # Save cleaned data
    clean.to_csv("out/customers_clean.csv", index=False)

    # Print required results
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")

    # Create two EDA charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    payment_churn = churn_rate_by(clean, "payment_mode")
    payment_churn.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("Payment Mode")

    support_churn = churn_rate_by(clean, "support_calls_last_3m")
    support_churn.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xlabel("Support Calls")

    plt.tight_layout()
    plt.savefig("out/eda.png")
    plt.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())

