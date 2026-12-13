"""Build the static demo page for churn-save-engine into site/.

Charts are the committed output of the run (docs/*.png). Tables carry the README's results;
the build asserts the headline figures against docs/results.json so the page cannot drift
from the committed run. Standard library only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import (chart_card, code, fig_img, flow, hbar, page, section, stats, table, write_site)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
assert R["synthetic"] is True
L, P, PL = R["leakage"], R["pilot"], R["policy"]
assert L["naive_auc"] == 1.0 and round(L["pit_auc"], 3) == 0.753 and L["pit_high_findings"] == 0
assert round(PL["uplift_policy"]["expected_net_incremental_revenue"]) == 353087
assert round(PL["risk_ranking_policy"]["expected_net_incremental_revenue"]) == 19617
assert round(PL["uplift_policy"]["net_incremental_revenue_dr"]) == 311207

# Lead with the replicate result: it is the claim a single randomized draw cannot support alone.
hero = stats(
    [
        ("5 of 5", "independent synthetic worlds where the uplift policy wins on ground truth"),
        (
            f'{L["naive_auc"]:.3f} to {L["pit_auc"]:.3f}',
            "holdout AUC: naive features vs point-in-time features; the audit gate blocks the first",
        ),
        (
            f'{P["churn_reduction"] * 100:.1f} points',
            f'churn reduction in the randomized pilot ({P["churn_control"]:.1%} control, {P["churn_treated"]:.1%} treated)',
        ),
        (
            "$353k vs $20k",
            "net revenue, uplift policy vs top-churn-risk policy, at the same $135k spend (synthetic ground truth)",
            "single randomized test set cannot resolve the gap; see below",
        ),
    ]
)

arch = flow(
    nodes={
        "data": ("Customers, usage, billing", "tickets, randomized outreach pilot", 0, 0),
        "feat": ("Point-in-time features", "events with ts <= cutoff", 1, 0),
        "gate": ("leakage-audit gate", "fails on any high finding", 2, 0),
        "churn": ("Calibrated churn model", "untreated customers only", 2, 1),
        "uplift": ("Uplift models", "T-learner, X-learner", 1, 1),
        "policy": ("Two contact policies", "top churn risk vs expected net value", 0, 1),
        "eval": ("Held-out randomized evaluation", "IPW, doubly robust, Qini / AUUC", 0, 2),
    },
    edges=[("data", "feat", None), ("feat", "gate", None), ("gate", "churn", None), ("churn", "uplift", None), ("uplift", "policy", None), ("policy", "eval", None)],
    mobile_order=["data", "feat", "gate", "churn", "uplift", "policy", "eval"],
)

gt_svg = hbar(
    [
        ("uplift policy", PL["uplift_policy"]["expected_net_incremental_revenue"], "#6d9bff"),
        ("top churn risk", PL["risk_ranking_policy"]["expected_net_incremental_revenue"], "#e0707a"),
        ("oracle (true uplift)", 462182, "#8fb3ff"),
    ],
    vmax=480000, title="Net incremental revenue, synthetic ground truth", fmt="${:,.0f}", label_w=170,
)
uplift_svg = hbar(
    [("true average uplift: " + k, v, "#6d9bff") for k, v in [("up to 10% risk", 0.002), ("10-30%", 0.082), ("30-50%", 0.181), ("50-70%", 0.203), ("70-85%", 0.152), ("above 85%", 0.062)]],
    vmax=0.25, title="True uplift by baseline churn risk", fmt="{:.3f}", label_w=250,
)

body = ""
body += section("plain", "In plain language", "<p>Companies with a retention budget usually call the customers most likely to leave. Many of those customers would leave anyway, and some would have stayed without a call, so part of the budget is wasted. This project uses a randomized test, where half the customers got outreach and half did not, to learn who actually responds to a call, then spends a fixed budget on those people. On synthetic data, outreach cut churn from 24.6% to 15.7%, and a safety check blocked a table of inputs that scored a fake-perfect 1.000 and replaced it with an honest 0.753. In 5 of 5 simulated worlds where the true answer is known the targeted approach came out ahead, but on the single pilot draw the measured gap is too noisy to call.</p>")
body += section(
    "what",
    "What it does",
    "<p>Churn models tell you who will leave. A retention team with a fixed budget needs to know who it can actually keep. Ranking customers by churn risk fills the contact list with customers who were never going to stay, customers who would have stayed anyway, "
    "and the occasional customer an unprompted call pushes out. This pipeline replaces \"contact the most likely to churn\" with \"contact whoever returns the most retained revenue per dollar\".</p>"
    "<p>It builds leakage-safe point-in-time features behind an audit gate, fits a calibrated churn model and uplift models from a randomized outreach pilot, and evaluates two contact policies on a held-out randomized set with IPW, doubly robust and Qini estimates.</p>",
)
body += section("arch", "Architecture", arch, "The leakage gate fails the run if the feature table contains any high-severity finding.")
body += section(
    "results",
    "Results",
    hero
    + "<p>30,000 synthetic customers, seed 42, cutoff 2025-06-30, a 90-day outcome window, a 50/50 randomized pilot. The data-generating process was written for this repo, so the numbers show how the methods behave when response varies by customer, not how any real business behaves.</p>"
    + "<h3>Leakage gate</h3>"
    + table(
        ["Feature table", "Holdout AUC", "High-severity audit findings"],
        [
            ["Naive: computed at data-pull time, joined to outcomes", "<strong>1.000</strong>", "7 (in <code>account_status</code>, <code>cancel_date</code>, <code>days_since_last_login</code>, <code>final_invoice_amount</code>, <code>winback_offers_sent</code>)"],
            ["Point-in-time", "<strong>0.753</strong>", "0"],
        ],
        numeric=(1,),
    )
    + "<p>Same booster, same split. The 1.000 is the model reading the answer key.</p>"
    + fig_img("img/leakage_auc.png", "Naive vs point-in-time features")
    + "<h3>Contact policy at a $135,000 budget (900 contacts at $150)</h3>"
    + chart_card("Net incremental revenue, synthetic ground truth", gt_svg, "The ground-truth column exists only because the data is synthetic. Both policies spend the full budget and share only 217 of their 900 contacts.")
    + table(
        ["Policy", "Net revenue, doubly robust", "Net revenue, IPW", "Net revenue, ground truth"],
        [
            ["<strong>Uplift policy (X-learner x value - cost)</strong>", "$311,207", "$43,736", "<strong>$353,087</strong>"],
            ["Contact the top churn risk", "$169,470", "$164,745", "$19,617"],
            ["Oracle policy (true uplift)", "$445,373", "$552,401", "$462,182"],
        ],
        numeric=(1, 2, 3),
    )
    + "<p><strong>Read this carefully.</strong> On this single draw of the pilot, uplift minus risk is +$141,736 by the doubly robust estimate (95% bootstrap CI -$262,942 to +$532,198) and -$121,010 by IPW (CI -$931,056 to +$643,247). Neither interval excludes zero: one randomized test set of 9,000 customers cannot resolve it, because a handful of large accounts decide the total.</p>"
    + fig_img("img/policy_sweep.png", "Policy value across budgets")
    + "<h3>Five independent synthetic worlds</h3>"
    + table(
        ["Measure", "Uplift policy", "Risk ranking"],
        [
            ["Net revenue, ground truth (mean of 5)", "<strong>$333,613</strong> (sd $59,026)", "$19,878 (sd $15,740)"],
            ["Net revenue, doubly robust (mean of 5)", "$208,146 (sd $245,643)", "$37,227 (sd $86,812)"],
            ["Net revenue, IPW (mean of 5)", "$241,838 (sd $234,334)", "-$7,545 (sd $113,479)"],
            ["Qini coefficient (mean of 5)", "93.8", "83.2"],
            ["Worlds where uplift wins", "5/5 ground truth, 4/5 IPW, 3/5 doubly robust, 4/5 Qini", ""],
        ],
    )
    + "<p>The uplift policy wins on ground truth every time. The randomized-test estimates agree on direction on average but are noisy per world, and in one or two of five worlds a single test set ranks the policies the wrong way. In production you would evaluate against a persistent randomized holdout that keeps accumulating.</p>"
    + "<h3>Uplift and calibration</h3>"
    + "<p>On a customer-count Qini curve, ranking by churn risk is competitive with the uplift models in this run (Qini coefficient 88.4 vs 88.0 for the X-learner). Risky customers are often persuadable in this synthetic business. "
    "The uplift model's advantage is knowing <em>how much</em> each save is worth: predicted uplift correlates 0.83 with true uplift versus 0.68 for churn risk, and that matters once you multiply by revenue and stop at positive net value. "
    "The boosted churn model was already well calibrated (Brier 0.1485 vs 0.1486 after isotonic calibration), so calibration did not move the metrics here.</p>"
    + chart_card("True uplift by baseline churn risk", uplift_svg, "Targeting by risk is wasteful at both extremes: sure things (under 10% risk) and lost causes (above 85%).")
    + fig_img("img/qini.png", "Qini curves")
    + fig_img("img/calibration.png", "Calibration"),
    "All data is synthetic. No real customer records are used.",
    synthetic=True,
)
body += section(
    "run",
    "Run it",
    code(
        "git clone https://github.com/cdtalley/churn-save-engine.git\n"
        "cd churn-save-engine\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev]"\n\n'
        "python -m churn_save run --out docs          # the single-world experiment\n"
        "python -m churn_save replicate --seeds 5     # five independent worlds"
    ),
)

html_text = page(
    repo="churn-save-engine",
    title="churn-save-engine: contact whoever returns the most retained revenue per dollar",
    tagline="Churn models tell you who will leave. This tells you who you can actually keep.",
    lede="A leakage-gated pipeline that turns a randomized outreach pilot into an uplift-based contact policy, evaluated against the usual 'call the top churn risks' rule. All results are from synthetic data.",
    sections=body,
    desc="Uplift-based retention targeting with a leakage-audit gate and randomized evaluation. Synthetic data. By Drake Talley.",
    kicker="churn-save-engine / live demo",
)
write_site(ROOT / "site", html_text, copy=[ROOT / "docs" / n for n in ("leakage_auc.png", "policy_sweep.png", "qini.png", "calibration.png")])
print("wrote site/index.html", len(html_text), "bytes")
