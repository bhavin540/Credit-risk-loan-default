"""Generate a realistic 50K-record loan dataset for credit risk analysis.

Mimics the structure of public lending datasets (e.g., Lending Club).
Default risk is driven by interpretable factors: DTI, income, credit score,
employment length, loan amount, and interest rate — so downstream models
find real signal.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 50_000

def main():
    income = RNG.lognormal(mean=11.0, sigma=0.5, size=N).round(0)  # ~$60K median
    credit_score = np.clip(RNG.normal(690, 55, N), 300, 850).round(0)
    emp_length = RNG.integers(0, 26, N)
    loan_amount = np.clip(RNG.lognormal(9.4, 0.6, N), 1_000, 40_000).round(-2)
    term = RNG.choice([36, 60], N, p=[0.7, 0.3])
    purpose = RNG.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "medical",
         "small_business", "car", "other"],
        N, p=[0.42, 0.22, 0.10, 0.06, 0.06, 0.07, 0.07])
    home = RNG.choice(["RENT", "MORTGAGE", "OWN"], N, p=[0.42, 0.46, 0.12])

    # Interest rate priced off credit score with noise
    int_rate = np.clip(28 - credit_score / 40 + RNG.normal(0, 1.5, N), 5.5, 30.99).round(2)
    dti = np.clip(RNG.normal(19, 8, N) + (loan_amount / income) * 40, 0, 60).round(2)

    # Latent default probability (logit of interpretable drivers)
    z = (
        -2.2
        + 0.045 * (dti - 19)
        - 0.010 * (credit_score - 690)
        - 0.35 * np.log(income / 60_000)
        + 0.00002 * (loan_amount - 12_000)
        + 0.08 * (int_rate - 12)
        - 0.03 * emp_length
        + 0.55 * (purpose == "small_business").astype(float)
        + 0.25 * (home == "RENT").astype(float)
    )
    p_default = 1 / (1 + np.exp(-z))
    default = (RNG.random(N) < p_default).astype(int)

    df = pd.DataFrame({
        "loan_id": np.arange(1, N + 1),
        "loan_amount": loan_amount,
        "term_months": term,
        "interest_rate": int_rate,
        "purpose": purpose,
        "annual_income": income,
        "employment_length_years": emp_length,
        "home_ownership": home,
        "credit_score": credit_score.astype(int),
        "dti": dti,
        "default": default,
    })

    # Inject realistic messiness for the cleaning step
    dirty_idx = RNG.choice(N, 1500, replace=False)
    df.loc[dirty_idx[:600], "annual_income"] = np.nan
    df.loc[dirty_idx[600:1000], "dti"] = np.nan
    df.loc[dirty_idx[1000:1200], "employment_length_years"] = -1  # bad sentinel
    dup = df.sample(300, random_state=1)
    df = pd.concat([df, dup], ignore_index=True)

    df.to_csv("data/loans_raw.csv", index=False)
    print(f"Wrote data/loans_raw.csv: {len(df):,} rows, default rate = {df['default'].mean():.1%}")

if __name__ == "__main__":
    main()
