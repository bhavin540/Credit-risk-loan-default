# Credit Risk Analysis & Loan Default Prediction

End-to-end credit risk pipeline: cleans 50K+ loan records, engineers predictive features, benchmarks Logistic Regression vs Random Forest for default prediction (~85% accuracy on hold-out set), and exports Power BI-ready datasets for risk dashboards.

## Project structure
```
├── generate_data.py        # Builds the 50K-record loan dataset (data/loans_raw.csv)
├── analysis.py             # Cleaning → EDA → feature engineering → modeling → exports
├── sql/risk_segmentation.sql   # High-risk segmentation queries (CTEs, window functions)
├── data/                   # Raw + cleaned datasets (CSV)
├── dashboard_exports/      # Aggregated CSVs consumed by the Power BI dashboard
└── dashboard/              # Power BI file (.pbix) + screenshots
```

## How to run
```bash
pip install -r requirements.txt
python generate_data.py
python analysis.py
```

## Key results
- Random Forest: ~85% accuracy on 20% hold-out set; Logistic Regression (class-balanced): ROC-AUC 0.75
- Default rate rises from 8% (income $120K+) to 24% (income <$40K)
- Strongest default drivers: DTI, credit score, interest rate, loan-to-income ratio

## Dashboard
Power BI dashboard built on `dashboard_exports/`: default trends by income band, credit band, purpose, and employment length, with drill-through to loan-level detail.

## Data note
Dataset is programmatically generated to mirror public lending data (e.g., Lending Club). To reproduce on real data, swap in the [Lending Club dataset from Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) and map the column names in `analysis.py`.
