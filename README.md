# churn-save-engine

**[Live demo: https://churn-save-engine.vercel.app](https://churn-save-engine.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://churn-save-engine.vercel.app)

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Churn models tell you who will leave. Whether a call keeps them is noisier, and this repo says when the evidence is too weak to call it.**

A retention team has a fixed budget for calls, offers and discounts. The usual playbook ranks customers by churn risk and contacts the top of the list. That list is full of customers who were never going to stay, customers who would have stayed anyway, and the occasional customer an unprompted call pushes out the door. `churn-save-engine` is an end-to-end pipeline that replaces "contact the most likely to churn" with "contact whoever returns the most retained revenue per dollar": leakage-safe point-in-time features, a calibrated churn model, an uplift model trained on a randomized outreach pilot, and a budgeted contact policy.

Everything below was generated and measured in this repository on **synthetic data**. No real customer records are used.

![Naive vs point-in-time features](docs/leakage_auc.png)

## In plain language

Companies with a retention budget usually call the customers most likely to leave. Many of those customers would leave anyway, and some would have stayed without a call, so part of the budget is wasted. This project uses a randomized test, where half the customers got outreach and half did not, to learn who actually responds to a call, then spends a fixed budget on those people. On synthetic data, outreach cut churn from 24.6% to 15.7%, and a safety check blocked a table of inputs that scored a fake-perfect 1.000 and replaced it with an honest 0.753. In 5 of 5 simulated worlds where the true answer is known the targeted approach came out ahead. On the single pilot draw, the 95% confidence interval for uplift minus risk ranking crosses zero (both the doubly robust estimate and inverse-propensity weighting), so that draw is not a measured win.

## Who pays for this

| Buyer | The decision it improves |
|---|---|
| **SaaS and subscription businesses** | Which accounts get a customer-success call or a renewal discount this quarter |
| **Telecom** | Which subscribers get a retention offer before the contract ends |
| **Higher-ed enrollment teams** | Which admitted or enrolled students get an advisor call to prevent a drop |

In all three, outreach costs money and the response varies by person. A model that only predicts churn cannot tell a team where that money does the most good.

## Production context

In a higher-education client engagement, Drake Talley rebuilt an inherited churn model. Its best feature was `exit_date`, a column that only exists after a customer leaves. Once the leak was found and removed, the honest model landed at **0.81 test AUC**, a number the team could defend. The write-up is [The Model Wasn't Broken. The Features Were.](https://medium.com/@cdraket/the-model-wasnt-broken-the-features-were-ee15ec1ce485), and the audit tool that came out of it is [leakage-audit](https://github.com/cdtalley/leakage-audit).

This repo is the next step of that story. Once the features are clean, the risk model is right, and it is still the wrong thing to rank outreach by. Churn risk answers "who leaves?". The business question is "whose decision does a call change?".

## Architecture

```mermaid
flowchart LR
    A[Customers, usage events,<br/>tickets, billing] --> B[Point-in-time features<br/>events with ts <= cutoff]
    O[Randomized outreach pilot<br/>treated vs control] --> D
    B --> G{{leakage-audit gate<br/>fails on any high finding}}
    G --> D[Train / validation / test split]
    D --> C[Calibrated churn model<br/>untreated customers only]
    D --> U[Uplift models<br/>T-learner and X-learner]
    C --> P1[Policy A: top churn risk]
    U --> P2[Policy B: expected net value<br/>uplift x value - cost, under budget]
    P1 --> E[Held-out randomized evaluation<br/>IPW, doubly robust, Qini / AUUC]
    P2 --> E
    E --> R[results.json, charts, summary.md]
```

| Stage | Module | What it does |
|---|---|---|
| Data | `synthetic.py` | A synthetic subscription business: plans, billing, usage and ticket events, a randomized outreach pilot, outcomes, and ground-truth response for evaluation only |
| Features | `features.py` | `build_features(data, cutoff)` reads only rows stamped on or before the cutoff. `build_naive_features` is the leaky version, kept to show the failure |
| Gate | `leakcheck.py` | Runs [leakage-audit](https://github.com/cdtalley/leakage-audit) and raises `LeakageError` on any high-severity finding |
| Models | `models.py` | Calibrated gradient-boosted churn model, T-learner and X-learner, calibration table, Qini curve, AUUC |
| Policy | `policy.py` | Budgeted uplift policy, risk-ranking baseline, IPW and doubly robust evaluation, paired bootstrap |
| Pipeline | `pipeline.py`, `report.py`, `cli.py` | End-to-end experiment, multi-world replication, artifacts |

## Design tradeoffs

- **Point-in-time features by construction.** Every feature is an aggregate over events with `ts <= cutoff`. A test deletes all post-cutoff events and asserts the feature table is identical, and another scrambles the outcome table and asserts nothing changes. The audit gate then checks the result as a second, independent line of defense.
- **The churn model trains on untreated customers only.** Its score means "will leave if we do nothing". Mixing treated rows in would blend the baseline with the treatment effect and quietly shrink the risk of exactly the customers outreach helps.
- **Uplift needs randomization.** A pilot with a randomized `treated` flag is what makes uplift identifiable. On observational outreach logs, the same code would learn who the team *chose* to contact. The pilot is the expensive part of the real-world version, and the README says so rather than hiding it.
- **T-learner and X-learner, picked on a validation split.** The T-learner is the simple baseline. The X-learner usually wins when one arm is small or the effect is smooth. The learner is chosen by validation Qini coefficient, never by test.
- **Policy value is `uplift x annual value - contact cost`.** A 30% chance to save a basic plan is worth less than a 10% chance to save an enterprise account. Customers with non-positive expected net value are never contacted, even if budget remains.
- **Honest evaluation under a heavy-tailed outcome.** Retained revenue is dominated by a few large accounts, so a single randomized test set is noisy. The pipeline reports the IPW estimate, a doubly robust estimate (same target, lower variance, still unbiased under randomization), bootstrap intervals, and a noise-free number from the synthetic ground truth. It also repeats the whole experiment over independent synthetic worlds. Results below show the noise rather than hide it.
- **Calibration is measured, not assumed.** Isotonic calibration is applied and compared with the raw booster. On this data the raw model was already close to calibrated, and the table says so.
- **Leakage-audit is a hard dependency.** It is installed from GitHub (`leakage-audit @ git+https://github.com/cdtalley/leakage-audit.git`) because it is not on PyPI.

## Results (synthetic data)

30,000 synthetic customers, seed 42, cutoff 2025-06-30, a 90-day outcome window, a 50/50 randomized outreach pilot, 55/15/30 train/validation/test split. Every number is produced by `python -m churn_save run --out docs` and saved to [`docs/results.json`](docs/results.json) and [`docs/summary.md`](docs/summary.md). The data-generating process was written for this repo, so these numbers show how the methods behave when response to outreach varies by customer. They are not a claim about any real business.

### The pilot

| | Churn within 90 days |
|---|---:|
| Control (no outreach) | 24.6% |
| Treated | 15.7% |
| Reduction | 8.9 points (95% CI 8.0 to 9.8) |

### Leakage gate

| Feature table | Holdout AUC | High-severity audit findings |
|---|---:|---:|
| Naive: computed at data-pull time, joined to outcomes | **1.000** | 7 (in `account_status`, `cancel_date`, `days_since_last_login`, `final_invoice_amount`, `winback_offers_sent`) |
| Point-in-time | **0.753** | 0 |

Same booster and same split in both rows. The 1.000 is the model reading the answer key. The full findings table is in [`docs/leakage_report.md`](docs/leakage_report.md).

### Calibrated churn model

Evaluated on the 4,506 untreated test customers.

| Model | AUC | Brier | ECE |
|---|---:|---:|---:|
| Gradient boosting, uncalibrated | 0.776 | 0.1485 | 0.0198 |
| Gradient boosting, isotonic calibrated | 0.776 | 0.1486 | 0.0203 |
| Reference: true baseline probability (oracle) | 0.792 | | |

Calibration did not move the needle here: the boosted model with shallow trees and L2 regularization is already well calibrated, and isotonic regression reproduced it (Brier 0.1486 vs 0.1485, within noise). The calibrated model is kept because the contact policy multiplies probabilities by dollars, and calibration is cheap insurance when the data shifts.

![Calibration](docs/calibration.png)

### Uplift

Ranking quality on the held-out randomized test set. AUUC is the area under the Qini curve (in incremental retained customers, x axis as a fraction of customers). The Qini coefficient is that area minus the random-targeting area.

| Ranking | AUUC | Qini coefficient | Correlation with true uplift |
|---|---:|---:|---:|
| Oracle (true uplift, evaluation only) | 304.6 | 105.6 | 1.00 |
| X-learner (selected on validation) | 287.0 | 88.0 | 0.83 |
| Churn risk | 287.4 | 88.4 | 0.68 |
| T-learner | 284.4 | 85.4 | 0.77 |
| Random | 186.3 | -12.7 | |

![Qini curves](docs/qini.png)

Plain reading: on a customer-count Qini curve, **ranking by churn risk is competitive with the uplift models in this run** (88.4 vs 88.0). In this synthetic business, risky customers are often persuadable. The uplift model's advantage is not in the order of the top of the list. It is in knowing *how much* each customer's save is worth: its predicted uplift tracks true uplift much more closely (0.83 vs 0.68 correlation), and that matters once you multiply by revenue and stop at positive net value.

The synthetic response curve has the shape that makes targeting by risk wasteful at the extremes:

| Baseline churn risk | Customers (test) | True average uplift |
|---|---:|---:|
| up to 10% (sure things) | 2,825 | 0.002 |
| 10% to 30% | 3,385 | 0.082 |
| 30% to 50% | 1,564 | 0.181 |
| 50% to 70% | 850 | 0.203 |
| 70% to 85% | 303 | 0.152 |
| above 85% (lost causes) | 73 | 0.062 |

### Contact policy: uplift vs "contact the top churn risk"

Budget $135,000 at $150 per contact: 900 contacts, 10% of the 9,000 test customers. Value of a save is 12 months of MRR. Both policies spend the full budget.

| Policy | Contacts | Net incremental revenue, doubly robust | Net incremental revenue, IPW | Net incremental revenue, synthetic ground truth |
|---|---:|---:|---:|---:|
| Uplift policy (X-learner x value - cost) | 900 | **$311,207** | $43,736 | **$353,087** |
| Contact the top churn risk | 900 | $169,470 | $164,745 | $19,617 |
| Oracle policy (true uplift) | 900 | $445,373 | $552,401 | $462,182 |

The two policies share only 217 of their 900 contacts each. Charts: [`docs/policy_sweep.png`](docs/policy_sweep.png).

**Read this table carefully.** On this single draw of the pilot, the measured difference is positive for the doubly robust estimate (uplift minus risk: **+$141,736**, 95% bootstrap CI -$262,942 to +$532,198) and negative for plain IPW (-$121,010, CI -$931,056 to +$643,247). Neither interval excludes zero. One randomized test set of 9,000 customers cannot resolve this, because a handful of large accounts decide the total. The ground-truth column, which only exists because the data is synthetic, shows the real gap: **$353,087 vs $19,617**, an expected $333,470 more net revenue from the uplift policy at the same spend. The risk-ranking policy barely clears its own cost.

![Policy value across budgets](docs/policy_sweep.png)

### Five independent synthetic worlds

To check that the single draw is not a fluke, `python -m churn_save replicate --seeds 5` reruns everything on five independent worlds (sim and split seeds 0 to 4, 30,000 customers each). Full table in [`docs/replicates.csv`](docs/replicates.csv).

| Measure | Uplift policy | Risk ranking |
|---|---:|---:|
| Net revenue, ground truth (mean over 5 worlds) | **$333,613** (sd $59,026) | $19,878 (sd $15,740) |
| Net revenue, doubly robust (mean over 5 worlds) | $208,146 (sd $245,643) | $37,227 (sd $86,812) |
| Net revenue, IPW (mean over 5 worlds) | $241,838 (sd $234,334) | -$7,545 (sd $113,479) |
| Qini coefficient (mean over 5 worlds) | 93.8 | 83.2 |
| Worlds where uplift wins | 5 of 5 on ground truth, 4 of 5 on IPW, 3 of 5 on doubly robust, 4 of 5 on Qini | |

Across worlds the uplift policy wins on ground truth every time. The randomized-test estimates agree on direction on average but are noisy per world, and in one to two of five worlds a single test set ranks the policies the wrong way. That is the honest cost of evaluating a revenue policy on a few thousand customers. In production you evaluate against a persistent randomized holdout that keeps accumulating.

## Quickstart

```bash
git clone https://github.com/cdtalley/churn-save-engine.git
cd churn-save-engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m churn_save run --out docs          # full experiment, writes results.json and charts
python -m churn_save replicate --seeds 5     # repeat over five independent synthetic worlds
pytest                                        # test suite
```

Use the pieces from Python:

```python
from churn_save.synthetic import SimConfig, generate_dataset
from churn_save.features import FEATURE_COLUMNS, labelled_frame
from churn_save.leakcheck import assert_no_leakage
from churn_save.models import UpliftModel
from churn_save.policy import Economics, uplift_policy

data = generate_dataset(SimConfig(n_customers=5000, seed=1))
frame = labelled_frame(data)  # point-in-time features + pilot labels
assert_no_leakage(frame[[*FEATURE_COLUMNS, "churned"]], "churned", data.cutoff)

model = UpliftModel("x").fit(
    frame[list(FEATURE_COLUMNS)], frame["treated"].to_numpy(), frame["churned"].to_numpy()
)
uplift = model.predict(frame[list(FEATURE_COLUMNS)])  # drop in churn probability if contacted
contact = uplift_policy(uplift, frame["annual_value"].to_numpy(), Economics(150.0, 30_000.0))
print(contact.sum(), "customers to contact")
```

A full run takes roughly 40 to 60 seconds on a laptop CPU. On a shared or busy machine, set `OMP_NUM_THREADS=1` to avoid thread oversubscription.

## Project structure

```
churn-save-engine/
├── src/churn_save/
│   ├── synthetic.py   # synthetic subscription business with a randomized outreach pilot
│   ├── features.py    # point-in-time features and the naive leaky builder
│   ├── leakcheck.py   # leakage-audit gate (LeakageError)
│   ├── models.py      # calibrated churn model, T/X-learners, Qini and AUUC
│   ├── policy.py      # contact policies, IPW and doubly robust evaluation, bootstrap
│   ├── pipeline.py    # end-to-end experiment and multi-world replication
│   ├── plots.py       # matplotlib charts
│   ├── report.py      # results.json, summary.md, charts
│   └── cli.py         # `churn-save run` and `churn-save replicate`
├── tests/             # pytest suite
├── docs/              # generated charts, results.json, summary.md, replicates.csv
├── Makefile
└── pyproject.toml
```

## Development

```bash
make test    # pytest
make lint    # ruff check + ruff format --check
```

The test suite has 48 tests. They cover the generator (determinism, randomization, heterogeneous response), the point-in-time guarantee, the leakage gate on both clean and leaky tables, Qini on known rankings, policy budgets, unbiasedness of the IPW and doubly robust estimators on a known effect, and the CLI end to end.

## Limitations

- **Synthetic data.** The response structure was written for this repo. Real uplift is usually weaker and noisier, and the right first move on a real business is a randomized pilot big enough to detect it.
- **One treatment, one outcome window.** Real programs have several offers, channels and delays. Multi-treatment uplift and survival-style outcomes are natural next steps.
- **Constant contact cost, 12-month value.** Per-channel costs, discount cost on saved customers and margin instead of revenue would change the policy and are easy to add.
- **Budget is a contact count.** There is no capacity model for call-center hours or fatigue from repeated contact.
- **Noisy single-run evaluation.** See the replicate table. Use a persistent holdout.

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
