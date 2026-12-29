# RiskLens

![CI](https://github.com/Charley-Ding/RiskLens/actions/workflows/ci.yml/badge.svg)

**[Try the live app](https://risklens-credit.streamlit.app/)**

![RiskLens Applicant tab](docs/applicant_tab.png)

RiskLens predicts whether a Lending Club personal loan will default, approves or declines it with a
profit-based cutoff, and explains each decision in plain language. A separate study on Home Credit
data measures how approval errors differ by gender and age.

This is a **historical study of Lending Club loans issued 2007–2015**. It is not a live lending
system, and it makes no claim about how the model would perform on today's borrowers.

**Main results** (2015 loans, never used for training):

| | |
|---|---|
| Ranking (AUC) | 0.688 |
| Predicted vs. actual default rate | 13.7% vs. 14.9% (the model underpredicts) |
| Profit vs. approving everyone | +$0.69M on $230M (+0.3%), with 99.8% approved |
| Wrongful-decline gap by gender (Home Credit, separate model) | 6.7 pts with one cutoff → 0.3 pts with group-specific cutoffs (research only) |

The short version: the model ranks risk moderately well (AUC 0.688), but on loans Lending Club had
**already approved and priced**, a risk cutoff adds very little profit.

---

## Problem

A lender has to decide which applications to approve, at what risk, and be able to say why. The
project asks three questions:

1. How well can default be predicted using only information available when someone applies?
2. Does turning that prediction into an approve/decline rule actually make money?
3. Do the decisions treat groups of applicants differently, and what does reducing the gap cost?

## Data

**Lending Club** ([Kaggle: wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club)),
2,260,701 loans issued 2007–2018. Filters:

- Finished loans only: *Fully Paid* (good), *Charged Off* or *Default* (bad).
- 36-month loans issued 2007–2015 only, so every loan had its full term to finish before the data
  ends in December 2018. Later loans that show as finished are biased toward early payoffs and
  early defaults.
- 2,749 loans marked "does not meet the credit policy" are dropped.

| Split | Issue dates | Loans | Default rate |
|---|---|---|---|
| Train | Jun 2007 – Dec 2013 | 172,988 | 12.4% |
| Validation | Jan – Dec 2014 | 162,570 | 13.7% |
| Test | Jan – Dec 2015 | 283,026 | 14.9% |

Default rates rise over time, which matters for calibration (see [Results](#results)).

**Home Credit Default Risk** ([Kaggle competition](https://www.kaggle.com/competitions/home-credit-default-risk)),
`application_train.csv` only, 307,507 applications. Used only for the fairness study, because
Lending Club has no gender or age fields.

The raw data is not in this repository (Kaggle's terms don't allow redistribution).

## Method

### Inputs: application-time information only

Every column was sorted into "known at application" or not. Payment history, recoveries,
updated credit scores, hardship and settlement fields are removed, because they reveal the
outcome. 22 of those columns are checked by an automated test.

The production model (**v2**) uses **56 inputs**. Two more were removed after an experiment:

| Removed | Why |
|---|---|
| Listing type | Set by Lending Club *after* its credit decision (whole vs. fractional sale). It describes funding, not the applicant. |
| State | Location can stand in for protected characteristics, which is a fair-lending risk. |

Lending Club's own grade, sub-grade and interest rate are left out of the model too, so it learns
from borrower data rather than copying Lending Club's score. A comparison model with them is
reported separately.

### Models

Logistic regression, XGBoost and LightGBM were compared with **time-based cross-validation**
(train on earlier years, score the next one: 2011, 2012, 2013) and tuned with **Optuna**.
XGBoost was chosen on 2014 validation data.

The v2 models reuse the hyperparameters tuned for the earlier 58-input model. **They were not
re-tuned** after the two inputs were removed.

### Calibration and decisions

- **Recalibration:** a Platt correction fitted on 2014 adjusts the probabilities without changing
  the ranking.
- **Profit:** each loan's actual profit is `total_pymnt − collection_recovery_fee − loan_amnt`, in raw
  dollars (no discounting or servicing fees). `total_pymnt` already includes recoveries; this was checked
  against the raw file.
- **Cutoff:** approve if the predicted probability of default is below the cutoff that maximizes
  2014 profit. That gives **44%**. The 2014 profit curve is nearly flat: every cutoff from 41% to
  53% is within $0.1M of the best, so 44% is not a precise optimum.
- An expected-profit rule using each loan's interest rate was also tested. It earned less on 2014
  ($180.52M vs. $180.64M), so it is reported as a comparison only.

### Choosing inputs and freezing choices (v2)

Three input sets were compared on 2014 only (`experiments/ablation.py`). Then the input list,
model file hash, calibration and cutoff were saved to `models/frozen_choices.json` and committed
**before** 2015 was scored. Later scripts check against that file and stop if anything differs.
Full write-up: [`docs/model_v2_change.md`](docs/model_v2_change.md).

### Explanations

SHAP values from XGBoost's exact TreeSHAP give the top reasons that raised and lowered risk for
each decision, scaled to the recalibrated probability. Each reason comes with a plain-language
sentence.

### Fairness study (Home Credit)

A separate LightGBM model trained without gender or age. Decision rule: approve the 85% of
applicants with the lowest risk (no profit data is available). Gaps are measured by gender and by
age band. One mitigation is tested: group-specific cutoffs that equalize the **wrongly-declined
rate** (applicants who would have repaid but were declined), often called *equal opportunity*.

### Monitoring

Each 2015 month is compared with 2014 using PSI (population stability index) for the 56 model
inputs and the predicted risk, plus listing type as a **loan-mix** signal (not a model input).
Calibration gap and AUC are tracked once outcomes are known.

| Trigger | Alert | Warning |
|---|---|---|
| Score shift (PSI of predicted risk) | > 0.25 | > 0.10 |
| Model input shift (PSI of any input) | > 0.25 | > 0.10 |
| Loan mix change (PSI of listing type) | > 0.25 | > 0.10 |
| Calibration gap (actual − predicted) | > 2 pts | > 1 pt |
| AUC drop vs. 2014 | > 0.02 | — |

## Results

### Prediction (2015 test loans)

| Model | AUC | PR-AUC | Calibration error (ECE) |
|---|---|---|---|
| Logistic regression | 0.680 | 0.254 | 0.017 |
| LightGBM | 0.685 | 0.265 | 0.021 |
| **XGBoost, raw** | 0.688 | 0.268 | 0.019 |
| **XGBoost, recalibrated (used for decisions)** | 0.688 | 0.268 | **0.012** |
| XGBoost + Lending Club grade (comparison) | 0.699 | 0.278 | 0.031 |

- XGBoost beats logistic regression by only about 0.009 AUC. Most of the signal is simple:
  income, FICO score, loan amount, recent new accounts and debt-to-income ratio are the largest
  effects.
- Adding the grade and rate raises AUC by about 0.011, so they carry some signal this model doesn't
  capture.
- **Calibration drifts.** Recalibrated on 2014, the model predicts an average 13.7% default rate on
  2015 loans; the actual rate was 14.9%. Ranking held up, but the probabilities are too optimistic.

### Decisions (2015)

| Rule | Approved | Default rate among approved | Profit |
|---|---|---|---|
| Approve everyone | 100% | 14.89% | $230.27M |
| **RiskLens: decline if risk ≥ 44%** | 99.8% | 14.82% | $230.96M |

The cutoff adds **+$0.69M (0.3%)**. The gain is small because these are loans Lending Club had
already approved: its own screening had removed the riskiest applicants, and riskier borrowers were
charged higher rates. What the model would add on the applicants Lending Club *rejected* is unknown
(see [Limitations](#limitations)).

### v1 vs. v2

| | v1 (58 inputs) | v2 (56 inputs) |
|---|---|---|
| 2015 AUC | 0.6882 | 0.6883 |
| 2015 calibration error (recalibrated) | 0.0122 | 0.0120 |
| Cutoff | 38% | 44% |
| 2015 profit vs. approving everyone | +$1.77M | +$0.69M |

Removing listing type and state left ranking and calibration unchanged. Profit fell, mainly
because the higher cutoff declines fewer applicants (0.2% vs. 1.0%). On 2015 a 33% cutoff would
have earned more, but choosing it would use the test set, so it is not used.

### Fairness (Home Credit, separate model)

| | Wrongly declined, one cutoff | Group-specific cutoffs |
|---|---|---|
| Women / men | 10.4% / 17.1% (gap 6.7 pts) | 12.5% / 12.8% (gap 0.3 pts) |
| Under 25 / 55 and over | 36.3% / 5.0% (gap 31.3 pts) | 13.4% / 12.5% (gap 1.3 pts) |

Age gaps are between the highest and lowest of all age bands; only the youngest and oldest are shown.

The gaps nearly close, and the overall approval rate barely moves (+0.1 to +0.2 pts). But someone
pays for it:

- **Women** and applicants **aged 35 and over** are wrongly declined more often (55 and over: 5.0%
  → 12.5%).
- More loans that later default get approved (defaulters approved +1.0 pts by gender, +1.9 pts by
  age), and the default rate among approved loans rises slightly (+0.09 / +0.16 pts).

With one cutoff, each group's average predicted risk is close to its actual default rate. That is
consistent with the gaps reflecting differences in recorded default rates, but it does not show
that the data or the outcomes are free of bias. Leaving gender and age out does not hide them: the
other inputs predict gender with AUC 0.90 and age 55+ with AUC 0.97.

### Monitoring (2015)

No model input shifted past PSI 0.10, and monthly AUC stayed between 0.679 and 0.696 (2014: 0.683).
Actual defaults ran above predictions every month, by more than 1 pt in 7 of 12. The one alert,
December, came from a **loan mix change**: whole-loan listings grew from 48% in 2014 to 80% by
December 2015 as large investors took over. Nine other months raised warnings. December's calibration gap (+1.9 pts) justifies
reviewing calibration; it does not by itself mean recalibration was needed.

## Limitations

- **Unknown outcomes for rejected applicants.** Only loans Lending Club approved have outcomes. The
  model never sees the people Lending Club turned away, so it can't say how it would do on them, and
  the profit result only covers already-approved loans. Lending Club's rejected-applications file
  was not used; methods for this (reject inference) are out of scope.
- **Historical and narrow.** 36-month Lending Club loans issued 2007–2015 only. 60-month loans were
  excluded, and the platform's borrowers and pricing changed after 2015.
- **2015 is not a fully untouched test set.** v2's choices were frozen before 2015 was scored, but
  2015 results had already been viewed with v1, including the listing-type shift that prompted the
  change.
- **Hyperparameters were not re-tuned for v2.**
- **Calibration drift.** Default rates rose from 2014 to 2015, and the recalibrated model still
  underpredicts by about 1.2 pts overall.
- **Simplified profit.** Raw dollars, no time value of money, no servicing fees or funding costs.
- **Removing State does not make the model fair.** Fairness was not measured on Lending Club data,
  which has no protected attributes. Other inputs may still correlate with protected
  characteristics.
- **The fairness study is separate.** It uses a different dataset and model, a random (not
  time-based) split because Home Credit has no dates, and a fixed 85% approval rate. Group-specific
  cutoffs are shown for research only; US fair-lending law generally prohibits using sex in credit
  decisions.
- **Precision and recall are reported at a 20% decline rate**, not at the 44% cutoff (which declines
  0.2%), so models can be compared at the same approval rate.

## How to run it

Requires Python 3.13. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Use the included model (no data needed)

The trained model, calibration, cutoff and report files are in the repository.

```powershell
python -m pytest                                  # 40 tests
python -m uvicorn api.main:app --port 8000        # API, docs at http://127.0.0.1:8000/docs
python -m streamlit run dashboard/app.py          # dashboard at http://localhost:8501
```

To have the dashboard call the API instead of loading the model itself, set
`$env:API_URL = "http://localhost:8000"` before starting it.

With Docker:

```powershell
docker compose up --build    # API on :8000, dashboard on :8501
```

### Rebuild everything from the raw data

1. Create a Kaggle API token, join the Home Credit competition, then download:
   ```powershell
   $env:KAGGLE_API_TOKEN = "your-token"
   kaggle datasets download -d wordsforthewise/lending-club -p data\raw --unzip
   kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data\raw
   Expand-Archive data\raw\application_train.csv.zip data\raw -Force
   ```
2. Run the pipeline in order:
   ```powershell
   python src\prepare_data.py               # filter, remove leakage, split by date
   python src\train_baseline.py             # logistic regression baseline
   python src\tune_models.py                # Optuna tuning (~50 min; logs to MLflow)
   python src\refit_models.py               # refit on the current input list, no re-tuning
   python src\freeze_choices.py             # record choices before scoring 2015
   python src\final_evaluation.py           # score 2015 once
   python src\profit_cutoff.py              # recalibrate, choose cutoff (checks frozen choices)
   python src\expected_profit.py            # expected-profit comparison rule
   python src\explain.py                    # SHAP reports
   python src\monitor.py                    # monthly drift and calibration
   python src\fairness_home_credit.py       # Home Credit study
   python scripts\export_dashboard_data.py  # small files the dashboard reads
   ```
   `freeze_choices.py` overwrites `models/frozen_choices.json`. Only rerun it if you mean to
   change the model.

### Experiment tracking

```powershell
python scripts\register_model.py --version-label <name>     # add a registry version
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db  # http://127.0.0.1:5000
```

The MLflow database is local and not in the repository.

### CI

GitHub Actions runs the tests on every push, builds both Docker images, and checks that the API
container returns the known prediction for `api/example_request.json` (PD 0.1587, approve).

## Repository layout

```
api/            FastAPI service and example request
dashboard/      Streamlit app, shared style, sample applicants
src/            data prep, training, calibration, decisions, SHAP, monitoring, fairness
scripts/        dashboard data export, sample selection, MLflow registration
experiments/    input ablation and v1 vs. v2 comparison
models/         served model, calibrator, decision policy, frozen choices
reports/        result tables and charts
docs/           model v2 change write-up
tests/          pytest suite
```
