import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 30000

states = ["Lagos", "Oyo", "FCT", "Kano", "Rivers", "Ogun", "Kaduna", "Enugu", "Anambra", "Delta"]

df = pd.DataFrame({
    "user_id": np.arange(1, n + 1),
    "state": rng.choice(states, n, p=[.25, .10, .12, .10, .08, .08, .07, .07, .07, .06]),
    "age_band": rng.choice(["18-24", "25-34", "35-44", "45+"], n, p=[.25, .40, .22, .13]),
    "channel": rng.choice(["App", "USSD"], n, p=[.65, .35]),
    "tenure_months": rng.integers(1, 49, n),
})

df["monthly_txn_count"] = rng.poisson(np.where(df["channel"] == "App", 14, 8))
df["avg_txn_value_ngn"] = rng.lognormal(8.5, 0.8, n).round(0)
df["days_since_last_txn"] = np.minimum(rng.exponential(8, n).round(), 60)
df["failed_txn_count"] = rng.poisson(0.5 + 0.05 * df["monthly_txn_count"])
df["support_tickets_30d"] = rng.poisson(0.4 + 0.3 * (df["failed_txn_count"] > 1))
df["monthly_revenue_ngn"] = (df["monthly_txn_count"] * df["avg_txn_value_ngn"] * 0.005).round(0)

# Churn depends on behaviour plus random noise, so it is not perfectly predictable
logit = (
    -0.8
    + 0.06 * df["days_since_last_txn"]
    + 0.35 * df["failed_txn_count"]
    + 0.40 * df["support_tickets_30d"]
    - 0.04 * df["tenure_months"]
    - 0.05 * df["monthly_txn_count"]
    + 0.30 * (df["channel"] == "USSD")
    + rng.normal(0, 0.8, n)
)
prob = 1 / (1 + np.exp(-logit))
df["churned"] = rng.binomial(1, prob)

df.to_csv("data/raw/nigeria_fintech.csv", index=False)
print(df.shape)
print("Churn rate:", df["churned"].mean().round(3))