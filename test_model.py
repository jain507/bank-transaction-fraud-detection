import joblib

# Load the portable model
artifact = joblib.load("bank_fraud_detection_portable.pkl")

# Verify successful deserialization
print("Portable model loaded successfully")

# Verify artifact components
print("Artifact keys:", artifact.keys())

# Verify model name and threshold
print("Model:", artifact["model_name"])
print("Threshold:", artifact["threshold"])

# Verify input feature count
print("Input features:", len(artifact["input_features"]))


import pandas as pd
import numpy as np

# Load the same test transactions
sample_transactions = pd.read_csv("test_transactions.csv")

# Load reference predictions
expected = np.load("expected_probabilities.npy")

# Generate predictions in the new environment
actual = artifact["pipeline"].predict_proba(
    sample_transactions
)[:, 1]

# Compare predictions
print("Expected predictions:", expected)
print("Actual predictions:", actual)

# Check exact equality
print("Exactly identical:", np.array_equal(expected, actual))

# Check numerical equivalence
print("Numerically equivalent:", np.allclose(
    expected, actual, rtol=1e-6, atol=1e-8
))

# Calculate maximum difference
print("Maximum difference:", np.max(np.abs(expected - actual)))
# Load edge case test fixtures
edge_cases = pd.read_csv(
    "edge_case_transactions.csv", index_col=0
)

expected_edge = np.load("edge_case_expected.npy")

# Generate predictions in the new environment
actual_edge = artifact["pipeline"].predict_proba(
    edge_cases
)[:, 1]

# Compare expected and actual predictions
edge_report = pd.DataFrame({
    "Expected": expected_edge,
    "Actual": actual_edge,
    "Difference": np.abs(expected_edge - actual_edge),
    "Passed": np.isclose(
        expected_edge, actual_edge,
        rtol=1e-6, atol=1e-8
    )
}, index=edge_cases.index)

print("\nEDGE CASE TEST REPORT")
print(edge_report)
# AUTOMATED ASSERTIONS

# Verify normal transaction prediction parity
np.testing.assert_allclose(
    actual, expected, rtol=1e-6, atol=1e-8
)

# Verify edge case prediction parity
np.testing.assert_allclose(
    actual_edge, expected_edge, rtol=1e-6, atol=1e-8
)

# Verify all predicted probabilities are between 0 and 1
all_probabilities = np.concatenate([actual, actual_edge])

assert np.all(
    (all_probabilities >= 0) & (all_probabilities <= 1)
), "Invalid fraud probabilities"

# Verify fraud alert decisions remain unchanged
threshold = artifact["threshold"]

np.testing.assert_array_equal(
    actual_edge >= threshold,
    expected_edge >= threshold
)

print("\nALL MODEL TESTS PASSED SUCCESSFULLY")