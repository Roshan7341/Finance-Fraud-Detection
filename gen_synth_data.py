"""Generate synthetic financial transactions for fraud detection (safe, no PII)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import random

RNG = np.random.default_rng(123)

MERCHANTS = [
    "groceries","fuel","electronics","gaming","travel","restaurants","fashion","utilities"
]

def main() -> None:
    out = Path("data")
    out.mkdir(parents=True, exist_ok=True)

    n = 20000
    amounts = RNG.lognormal(mean=4.8, sigma=1.0, size=n) * 10
    merchant_category = [random.choice(MERCHANTS) for _ in range(n)]
    device_trust_score = np.clip(RNG.normal(0.6, 0.25, size=n), 0, 1)
    num_recent_transactions = RNG.integers(0, 40, size=n)
    account_age_days = RNG.integers(1, 3650, size=n)
    transaction_hour = RNG.integers(0, 24, size=n)
    is_international = RNG.choice([0,1], size=n, p=[0.88, 0.12])
    card_present = RNG.choice([0,1], size=n, p=[0.7, 0.3])
    failed_logins_24h = RNG.integers(0, 6, size=n)

    cat_bump = np.array([0.25 if m in {"electronics","gaming","travel"} else 0.0 for m in merchant_category])
    score = (
        0.0018 * amounts
        + 0.6 * (1 - device_trust_score)
        + 0.04 * (num_recent_transactions > 20)
        + 0.0005 * (365 - np.minimum(account_age_days, 365))
        + 0.18 * (transaction_hour <= 4)
        + 0.35 * is_international
        + 0.22 * (1 - card_present)
        + 0.08 * failed_logins_24h
        + cat_bump
    )

    prob = 1 / (1 + np.exp(-(score - 2.8)))
    prob = np.clip(prob + RNG.normal(0, 0.02, size=n), 0, 1)
    y = RNG.binomial(1, prob * 0.35, size=n)

    df = pd.DataFrame({
        "transaction_amount": amounts.round(2),
        "merchant_category": merchant_category,
        "device_trust_score": device_trust_score.round(3),
        "num_recent_transactions": num_recent_transactions,
        "account_age_days": account_age_days,
        "transaction_hour": transaction_hour,
        "is_international": is_international,
        "card_present": card_present,
        "failed_logins_24h": failed_logins_24h,
        "is_fraud": y
    })

    df.to_csv(out/"transactions_synth.csv", index=False)
    print(f"Wrote {len(df)} rows to {out/'transactions_synth.csv'}")

if __name__ == "__main__":
    main()
