"""
Example Dataset Generator — AutoEDA Pro
Generates a realistic, intentionally messy dataset for testing the full pipeline.
Simulates real-world issues: mixed types, missing values, outliers, duplicates.
"""

import random
import numpy as np
import pandas as pd
from pathlib import Path

random.seed(42)
np.random.seed(42)


def generate_messy_customer_dataset(n: int = 2000, output_path: str = "data/example_dataset.csv") -> pd.DataFrame:
    """
    Generates a messy customer churn dataset with intentional data quality issues.
    Features: demographics, usage stats, billing, churn label.
    """

    # --- Base clean data ---
    ages = np.random.normal(42, 14, n).astype(int).clip(18, 85)
    tenure_months = np.random.exponential(24, n).astype(int).clip(1, 72)
    monthly_charges = np.random.normal(65, 25, n).clip(20, 150)
    total_charges = tenure_months * monthly_charges * np.random.normal(1.0, 0.05, n)
    num_products = np.random.choice([1, 2, 3, 4, 5], n, p=[0.3, 0.35, 0.2, 0.1, 0.05])
    support_calls = np.random.poisson(2, n)
    login_freq_weekly = np.random.exponential(3, n).clip(0, 20)

    # Churn probability (target)
    churn_prob = (
        0.1
        + 0.3 * (monthly_charges > 100) / 100
        + 0.2 * (support_calls > 4)
        + 0.15 * (tenure_months < 6)
        - 0.1 * (num_products >= 3)
    )
    churn = (np.random.random(n) < churn_prob.clip(0.05, 0.85)).astype(int)

    # --- Categorical features ---
    gender = np.random.choice(["Male", "Female", "Other"], n, p=[0.47, 0.47, 0.06])
    contract = np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    payment_method = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )
    internet_service = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    region = np.random.choice(["North", "South", "East", "West", "Central"], n)

    # Signup date (datetime)
    base_date = pd.Timestamp("2018-01-01")
    signup_dates = [
        (base_date + pd.Timedelta(days=int(random.uniform(0, 2000)))).strftime("%Y-%m-%d")
        for _ in range(n)
    ]

    # Customer ID
    customer_ids = [f"CUST-{str(i+1001).zfill(5)}" for i in range(n)]

    # --- Build clean DataFrame ---
    df = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_dates,
        "age": ages,
        "gender": gender,
        "region": region,
        "contract": contract,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "tenure_months": tenure_months,
        "num_products": num_products,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.round(2),
        "support_calls": support_calls,
        "login_freq_weekly": login_freq_weekly.round(2),
        "churn": churn,
    })

    # =====================================================================
    # Inject data quality issues (realistic mess)
    # =====================================================================

    # 1. Missing values — random across different columns
    for col, rate in [
        ("age", 0.04),
        ("monthly_charges", 0.06),
        ("total_charges", 0.08),
        ("support_calls", 0.03),
        ("internet_service", 0.05),
        ("login_freq_weekly", 0.07),
        ("payment_method", 0.04),
    ]:
        mask = np.random.random(n) < rate
        df.loc[mask, col] = np.nan

    # 2. Outliers in numeric columns
    outlier_idx = np.random.choice(n, 30, replace=False)
    df.loc[outlier_idx[:10], "monthly_charges"] = np.random.uniform(500, 2000, 10)
    df.loc[outlier_idx[10:20], "total_charges"] = np.random.uniform(50000, 200000, 10)
    df.loc[outlier_idx[20:], "support_calls"] = np.random.randint(50, 200, 10)

    # 3. Mixed-type numeric column (some values stored as strings)
    str_idx = np.random.choice(n, 80, replace=False)
    df["monthly_charges"] = df["monthly_charges"].astype(object)
    df.loc[str_idx, "monthly_charges"] = df.loc[str_idx, "monthly_charges"].apply(
        lambda x: f"${x:.2f}" if pd.notna(x) else x
    )

    # 4. Inconsistent categorical values
    inconsistent_idx = np.random.choice(n, 60, replace=False)
    df.loc[inconsistent_idx[:20], "gender"] = df.loc[inconsistent_idx[:20], "gender"].str.upper()
    df.loc[inconsistent_idx[20:40], "gender"] = df.loc[inconsistent_idx[20:40], "gender"].str.lower()
    df.loc[inconsistent_idx[40:], "contract"] = df.loc[inconsistent_idx[40:], "contract"].apply(
        lambda x: x.replace("-", "_") if pd.notna(x) else x
    )

    # 5. Duplicate rows
    dup_rows = df.sample(25, random_state=7)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # 6. Whitespace in string columns
    ws_idx = np.random.choice(len(df), 40, replace=False)
    df.loc[ws_idx, "region"] = "  " + df.loc[ws_idx, "region"].fillna("") + "  "

    # 7. Numeric values stored as comma-formatted strings
    comma_idx = np.random.choice(len(df), 30, replace=False)
    df["total_charges"] = df["total_charges"].astype(object)
    df.loc[comma_idx, "total_charges"] = df.loc[comma_idx, "total_charges"].apply(
        lambda x: f"{float(x):,.2f}" if pd.notna(x) and x != "" else x
    )

    # Shuffle rows
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Example dataset saved: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Churn rate: {df['churn'].mean():.2%}")
    print(f"   Missing cells: {df.isnull().sum().sum()}")
    print(f"   Duplicate rows: {df.duplicated().sum()}")
    return df


if __name__ == "__main__":
    df = generate_messy_customer_dataset(n=2000, output_path="data/example_dataset.csv")
    print("\nColumn info:")
    print(df.dtypes)
    print("\nMissing values per column:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
