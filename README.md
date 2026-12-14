# Loan Default Risk Model & Profit-Based Approval Policy

**Business problem:** a home-equity lender needs to decide which applications to approve. Approving a borrower who defaults costs far more than a good loan earns, so the goal isn't just to *predict* default. It's to set an approval policy that **maximizes portfolio profit**.

## Key results (held-out test set, 1,192 applications)

| | |
|---|---|
| **Best model** | Gradient boosting: **AUC 0.959**, KS 0.81 (5-fold CV AUC 0.961 ± 0.006) |
| **Baseline** | Logistic regression: AUC 0.879, KS 0.67 |
| **Strongest risk signal** | Applicants with **no debt-to-income ratio on file default 62% of the time**, vs. 8.6% for those who report it |
| **Profit-optimal policy** | Approve if predicted default probability < **0.07**: approves **72.9%** of applicants, cuts the approved default rate to **2.3%** |
| **Business impact** | Expected profit **$1.41M** vs. **$0.86M** with a standard 0.5 cut-off (**+64%**) and **−$0.79M** if everyone is approved |

![Profit curve](figures/04_profit_curve.png)

## Recommendation

1. **Score every application** with the gradient-boosting model and approve below PD 0.07. Send borderline scores to manual underwriting instead of auto-declining them.
2. **Make debt-to-income a required field.** Missing DTI is the single most predictive feature, which points to a process gap in the application, not just a data-quality issue.
3. **Re-tune the cut-off with the lender's real economics.** This analysis assumes a 10% margin on good loans and a 60% loss given default. The notebook recomputes the optimal threshold for any values.

## Approach

| Step | Method | Why |
|---|---|---|
| Missing data | Median/mode imputation **plus** a DEBTINC-missing flag and a missing-field count | Missingness was strongly predictive, so it's kept as information rather than hidden |
| Feature engineering | Loan-to-value ratio: (mortgage due + loan) ÷ property value | Standard collateral-risk measure in lending |
| Models | Logistic regression (interpretable baseline) vs. histogram gradient boosting | Shows the accuracy gained from non-linear interactions |
| Validation | Stratified 80/20 split; **5-fold CV on training data only** | Keeps the test set unseen for an honest estimate |
| Metrics | ROC-AUC, **KS statistic** (standard in credit scoring), Brier score, calibration curve | Ranking power *and* probability accuracy both matter for pricing |
| Explainability | Permutation importance | Shows which factors drive decisions, needed for credit governance |
| Decision policy | **Profit curve** over all thresholds (margin vs. loss given default) | Turns model scores into a defensible business rule |

| Risk drivers | ROC & calibration |
|---|---|
| ![drivers](figures/01_risk_drivers.png) | ![roc](figures/02_roc_calibration.png) |

![Feature importance](figures/03_feature_importance.png)

## Data

**HMEQ** (home equity loans): 5,960 applications with a 19.9% default rate. It's a widely used public credit-risk teaching dataset with 12 features, including loan amount, mortgage due, property value, years at job, derogatory reports, delinquent credit lines, age of oldest credit line, recent inquiries, number of credit lines, and debt-to-income ratio. File: [`LDP/hmeq.csv`](LDP/hmeq.csv).

## Limitations

- A single snapshot with no application dates, so there's no out-of-time validation. In production, validate on later vintages.
- The profit assumptions are illustrative.
- A production credit model also needs fair-lending review (ECOA / Reg B), adverse-action reason codes, and ongoing monitoring for drift.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook loan_default_risk.ipynb   # about 15 seconds
```

| File | Contents |
|---|---|
| `loan_default_risk.ipynb` | Full analysis with outputs |
| `src/credit_risk.py` | Feature engineering, model pipelines, KS statistic, profit curve |
| `LDP/hmeq.csv` | Dataset |
| `figures/` | Charts |

**Skills shown:** credit risk modeling · scikit-learn pipelines · gradient boosting · model validation · explainability · cost-sensitive decision-making
