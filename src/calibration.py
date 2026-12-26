"""Objects saved with joblib must live in an importable module (not a script's
__main__), so the API and other scripts can load them."""
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression


def realized_profit(df) -> np.ndarray:
    """Actual dollars: total_pymnt already includes recoveries."""
    return (df["total_pymnt"] - df["collection_recovery_fee"] - df["loan_amnt"]).to_numpy()


class PlattCalibrator:
    """p_cal = sigmoid(a * logit(p_raw) + b)."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p_raw, y):
        self.lr.fit(self._logit(p_raw), y)
        return self

    def predict(self, p_raw):
        return self.lr.predict_proba(self._logit(p_raw))[:, 1]


class LoanEconomics:
    """Per-dollar gain if repaid and loss if defaulted, linear in int_rate."""

    def fit(self, df, y):
        ratio = realized_profit(df) / df["loan_amnt"].to_numpy()
        r = df[["int_rate"]].to_numpy()
        self.good = LinearRegression().fit(r[y == 0], ratio[y == 0])
        self.bad = LinearRegression().fit(r[y == 1], ratio[y == 1])
        return self

    def gain_ratio(self, df):
        return self.good.predict(df[["int_rate"]].to_numpy())

    def loss_ratio(self, df):
        return -self.bad.predict(df[["int_rate"]].to_numpy())

    def expected_return(self, df, pd_cal):
        return (1 - pd_cal) * self.gain_ratio(df) - pd_cal * self.loss_ratio(df)
