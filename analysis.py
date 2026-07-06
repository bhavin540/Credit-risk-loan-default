"""Credit Risk Analysis & Loan Default Prediction — end-to-end pipeline.

Steps: load raw data -> clean -> EDA summaries -> feature engineering ->
train/evaluate Logistic Regression & Random Forest -> export dashboard CSVs.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# ---------- 1. Load & clean ----------
df = pd.read_csv("data/loans_raw.csv")
print(f"Raw: {len(df):,} rows")

df = df.drop_duplicates(subset="loan_id")
df.loc[df["employment_length_years"] < 0, "employment_length_years"] = np.nan
df["annual_income"] = df["annual_income"].fillna(df["annual_income"].median())
df["dti"] = df["dti"].fillna(df["dti"].median())
df["employment_length_years"] = df["employment_length_years"].fillna(
    df["employment_length_years"].median())
print(f"Clean: {len(df):,} rows, default rate = {df['default'].mean():.1%}")
df.to_csv("data/loans_clean.csv", index=False)

# ---------- 2. Feature engineering ----------
df["loan_to_income"] = df["loan_amount"] / df["annual_income"]
df["income_band"] = pd.cut(df["annual_income"], [0, 40e3, 75e3, 120e3, np.inf],
                           labels=["<40K", "40-75K", "75-120K", "120K+"])
df["credit_band"] = pd.cut(df["credit_score"], [0, 620, 680, 740, 850],
                           labels=["Subprime", "Near-prime", "Prime", "Super-prime"])

# ---------- 3. EDA summaries ----------
print("\nDefault rate by credit band:")
print(df.groupby("credit_band", observed=True)["default"].mean().round(3))
print("\nDefault rate by income band:")
print(df.groupby("income_band", observed=True)["default"].mean().round(3))

# ---------- 4. Modeling ----------
features_num = ["loan_amount", "term_months", "interest_rate", "annual_income",
                "employment_length_years", "credit_score", "dti", "loan_to_income"]
features_cat = ["purpose", "home_ownership"]
X = df[features_num + features_cat]
y = df["default"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pre = ColumnTransformer([
    ("num", StandardScaler(), features_num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), features_cat),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=14, random_state=42, n_jobs=-1),
}
results = []
for name, mdl in models.items():
    pipe = Pipeline([("pre", pre), ("model", mdl)])
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)[:, 1]
    acc, auc = accuracy_score(y_te, pred), roc_auc_score(y_te, proba)
    results.append({"model": name, "accuracy": round(acc, 4), "roc_auc": round(auc, 4)})
    print(f"\n{name}: accuracy={acc:.3f}  ROC-AUC={auc:.3f}")
    print(classification_report(y_te, pred, digits=3))

pd.DataFrame(results).to_csv("dashboard_exports/model_results.csv", index=False)

# ---------- 5. Dashboard exports (for Power BI) ----------
df.groupby(["income_band", "credit_band"], observed=True).agg(
    loans=("loan_id", "count"), default_rate=("default", "mean"),
    avg_loan=("loan_amount", "mean")).round(3).reset_index().to_csv(
    "dashboard_exports/default_by_income_credit.csv", index=False)

df.groupby("purpose").agg(
    loans=("loan_id", "count"), default_rate=("default", "mean"),
    avg_rate=("interest_rate", "mean")).round(3).reset_index().to_csv(
    "dashboard_exports/default_by_purpose.csv", index=False)

emp_band = pd.cut(df["employment_length_years"], [-0.1, 2, 5, 10, 30],
                  labels=["0-2y", "3-5y", "6-10y", "10y+"])
df.groupby(emp_band, observed=True).agg(
    loans=("loan_id", "count"), default_rate=("default", "mean")).round(3)\
    .reset_index().to_csv("dashboard_exports/default_by_employment.csv", index=False)

print("\nDashboard exports written to dashboard_exports/")
