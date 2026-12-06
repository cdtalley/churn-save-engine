# Leakage audit: target `churned`

Rows: 30,000 | positive rate: 20.1% | findings: 10

| Severity | Column | Check | Score | Detail |
|---|---|---|---|---|
| high | `account_status` | single_feature_auc | 1.000 | this column alone reaches out-of-fold AUC 1.000 |
| high | `cancel_date` | single_feature_auc | 1.000 | this column alone reaches out-of-fold AUC 1.000 |
| high | `cancel_date` | missingness_proxy | 1.000 | null in 0.0% of positives vs 100.0% of negatives; missingness itself encodes the label |
| high | `cancel_date` | post_cutoff_dates | 1.000 | 100.0% of non-null values fall after the prediction time |
| high | `final_invoice_amount` | single_feature_auc | 1.000 | this column alone reaches out-of-fold AUC 1.000 |
| high | `winback_offers_sent` | single_feature_auc | 1.000 | this column alone reaches out-of-fold AUC 1.000 |
| high | `days_since_last_login` | single_feature_auc | 0.978 | this column alone reaches out-of-fold AUC 0.978 |
| low | `cancel_date` | suspicious_name | 1.000 | name matches outcome-like pattern /cancel/; confirm it is known at prediction time |
| low | `final_invoice_amount` | suspicious_name | 1.000 | name matches outcome-like pattern /final/; confirm it is known at prediction time |
| low | `winback_offers_sent` | suspicious_name | 1.000 | name matches outcome-like pattern /winback/; confirm it is known at prediction time |
