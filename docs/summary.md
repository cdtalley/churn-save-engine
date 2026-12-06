# churn-save-engine results (synthetic data)

30,000 synthetic customers, seed 42.

## Leakage gate
- Naive table holdout AUC 1.000; flagged: `account_status`, `cancel_date`, `days_since_last_login`, `final_invoice_amount`, `winback_offers_sent`
- Point-in-time table holdout AUC 0.753; high-severity findings 0

## Churn model (untreated test customers)
| model | AUC | Brier | ECE |
|---|---:|---:|---:|
| uncalibrated | 0.776 | 0.1485 | 0.0198 |
| isotonic calibrated | 0.776 | 0.1486 | 0.0203 |

## Uplift (selected on validation: x_learner)
| ranking | AUUC | Qini coefficient |
|---|---:|---:|
| t_learner | 284.4 | 85.4 |
| x_learner | 287.0 | 88.0 |
| churn_risk | 287.4 | 88.4 |
| oracle | 304.6 | 105.6 |
| random | 186.3 | -12.7 |

## Policy (budget $135,000, $150 per contact)
| policy | contacts | spend | net, doubly robust | net, IPW | expected net (truth) |
|---|---:|---:|---:|---:|---:|
| uplift | 900 | $135,000 | $311,207 | $43,736 | $353,087 |
| risk ranking | 900 | $135,000 | $169,470 | $164,745 | $19,617 |
| oracle | 900 | $135,000 | $445,373 | $552,401 | $462,182 |

Net difference, uplift minus risk, doubly robust: $141,736 (95% bootstrap CI $-262,942 to $532,198)
Net difference, uplift minus risk, IPW: $-121,010 (95% bootstrap CI $-931,056 to $643,247)
