# AllLife Bank – Personal Loan Prediction

A machine learning project that predicts which liability customers (depositors) of AllLife Bank are most likely to accept a personal loan offer, so marketing campaigns can be targeted more effectively.

## Business Context

AllLife Bank is a US bank with a growing customer base, most of whom are liability customers (depositors) rather than borrowers. The bank wants to grow its much smaller base of asset customers (borrowers) by converting existing depositors into personal loan customers — a strategy that would both deepen the customer relationship and increase interest income.

A previous targeted marketing campaign for depositors achieved a healthy conversion rate of over 9%, encouraging the retail marketing team to design more cost-effective campaigns with better target marketing.

## Objective

To predict whether a liability customer will accept a personal loan, understand which customer attributes are the strongest predictors of loan uptake, and identify which customer segments to prioritize in future campaigns.

**Data:** `data/Loan_Modelling.csv` — 5,000 customer records with attributes including age, years of professional experience, income, family size, average credit card spend, education level, mortgage value, and existing product relationships (securities account, CD account, online/mobile banking, credit card), alongside the target: whether the customer accepted a personal loan in the last campaign.

Roughly 90% of customers did **not** accept a personal loan and 10% did — a meaningfully imbalanced target that's preserved across the train/test split.

## Approach

1. **EDA** — univariate analysis of mortgage, age, income, and credit card spend distributions; bivariate analysis of loan acceptance against age, education, family size, and online banking usage
2. **Data preprocessing** — sanity checks (no missing values or duplicates found), encoding of categorical fields, train/test split with class balance preserved
3. **Model building** — a baseline Decision Tree Classifier, evaluated primarily on **recall** (missing a genuine loan prospect is the more costly error)
4. **Model improvement** — pre-pruning and post-pruning of the decision tree to reduce overfitting and improve generalization
5. **Model comparison** — comparing baseline vs. pre-pruned vs. post-pruned trees on recall, precision, F1, and accuracy
6. **Actionable insights** — translating feature importance into concrete customer segments to target

## Results

The **baseline decision tree** achieved 87% recall on the test set. After **pre-pruning**, recall improved to ~97% on both train and test data, showing much better generalization. The **post-pruned tree** performed best overall — near-perfect recall on train (1.0) and test (~0.99) — and was selected as the final model, using more of the available features (Income, CCAvg, Family, and Education being most influential).

Key business insights:
- **Income** is the single strongest predictor of loan acceptance, followed by **education level**, **average credit card spend (CCAvg)**, and **family size**.
- High-income, highly-educated customers with larger families are the strongest loan candidates — worth prioritizing with premium, personalized offers.
- High-income customers with small families but lower education are unlikely to accept a loan and can be deprioritized.
- Low-income customers with low credit card spend are poor candidates; low-income customers with unusually high credit card spend are a segment worth testing further.

## Repository Structure

```
AllLife-Bank-Personal-Loan-Prediction/
├── notebooks/
│   └── Personal_Loan_Prediction.ipynb   # Full analysis & modeling code
├── reports/
│   └── Personal_Loan_Prediction.html    # Rendered notebook (view without running code)
├── data/
│   └── Loan_Modelling.csv
├── requirements.txt
└── README.md
```

## Getting Started

```bash
git clone https://github.com/<your-username>/AllLife-Bank-Personal-Loan-Prediction.git
cd AllLife-Bank-Personal-Loan-Prediction
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Personal_Loan_Prediction.ipynb
```

Prefer not to run any code? Open `reports/Personal_Loan_Prediction.html` directly in a browser to see the full analysis with all outputs already rendered.

## Tech Stack

Python · pandas · NumPy · scikit-learn (Decision Trees) · Matplotlib · Seaborn

## License

This project is shared for educational and portfolio purposes.
