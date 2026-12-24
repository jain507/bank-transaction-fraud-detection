import pandas as pd

# Required historical customer features
HISTORICAL_FEATURES = [
    "customer_age",
    "account_age_months",
    "average_transaction_amount",
    "account_balance",
    "transactions_last_24h",
    "amount_last_24h",
    "failed_transactions_24h",
    "previous_confirmed_fraud_count"
]


def get_customer_profile(df, customer_id, transaction_time):

    # Convert input into Pandas timestamp
    transaction_time = pd.Timestamp(transaction_time)

    # Filter customer records and exclude future transactions
    history = df[
        (df["customer_id"] == customer_id) &
        (df["transaction_timestamp"] < transaction_time)
    ]

    # Handle unavailable historical records
    if history.empty:
        return None

    # Sort transactions from latest to oldest
    history = history.sort_values(
        "transaction_timestamp", ascending=False
    )

    # Select latest eligible record
    latest = history.iloc[0]

    # Return historical customer features
    return latest[HISTORICAL_FEATURES].to_dict()