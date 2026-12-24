import pandas as pd
from customer_lookup import get_customer_profile

# Load dataset and convert timestamp column
df = pd.read_csv(
    "bank_transactions_100000.csv",
    parse_dates=["transaction_timestamp"]
)

# Test point-in-time lookup
profile = get_customer_profile(
    df, "C04394", "2025-06-10 12:00:00"
)

assert profile["account_balance"] == 54223.05

# Test latest available record
profile = get_customer_profile(
    df, "C04394", "2025-06-16 12:00:00"
)

assert profile["account_balance"] == 33898.49

# Test unavailable historical records
assert get_customer_profile(
    df, "C04394", "2024-12-31"
) is None

# Test invalid customer
assert get_customer_profile(
    df, "INVALID_ID", "2025-06-10"
) is None

print("ALL CUSTOMER LOOKUP TESTS PASSED")