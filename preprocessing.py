from sklearn.base import BaseEstimator, TransformerMixin


class MissingValueTreatment(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        # Learn medians from training data
        self.balance_median_ = X["account_balance"].median()
        self.distance_median_ = X["distance_from_home_km"].median()

        return self

    def transform(self, X):

        X = X.copy()

        # Create missing indicators
        X["balance_missing"] = X["account_balance"].isna().astype(int)
        X["distance_missing"] = X["distance_from_home_km"].isna().astype(int)

        # Categorical imputation
        X["merchant_category"] = X["merchant_category"].fillna("Unknown")

        # Numerical imputation
        X["account_balance"] = X["account_balance"].fillna(
            self.balance_median_
        )

        X["distance_from_home_km"] = X["distance_from_home_km"].fillna(
            self.distance_median_
        )

        # Identify zero account balances
        X["zero_balance_flag"] = (X["account_balance"] == 0).astype(int)

        # Recalculate ratio safely
        X["amount_to_balance_ratio"] = (
            X["transaction_amount"] /
            X["account_balance"].replace(0, 1)
        )

        return X