# Model v2: Listing Type and State removed

RiskLens is a historical study of Lending Club 36-month loans issued 2007–2015.
It is not a live lending system.

## What changed

The production model no longer uses two inputs:

| Input | Why it was removed |
|---|---|
| Listing type (`initial_list_status`) | Lending Club set it **after** its own credit decision, when it chose to sell the loan whole to one investor or in fractions. It describes how the loan was funded, not the applicant. |
| State (`addr_state`) | Location can act as a proxy for protected characteristics, which is a fair-lending risk. |

Removing State does **not** make the model fair. It removes one known proxy; other inputs can
still correlate with protected characteristics. Fairness was not re-measured on Lending Club
data, which has no protected attributes. The Home Credit fairness study uses a separate model
and is unchanged.

Listing type is still **monitored**, as a change in loan mix. It is not a model input.

## How the decision was made

1. **Experiment** (`experiments/ablation.py`, branch `experiment/input-ablation`): three input
   sets were compared using 2007–2013 training data and 2014 validation data only. 2015 was not
   loaded. Results: `experiments/ablation/`.
2. **Retrain** (`src/refit_models.py`): all three compared models (logistic regression,
   XGBoost, LightGBM) and the "with grade" comparison were refit without the two inputs.
   **Hyperparameters were not re-tuned.** They come from the Optuna run on the earlier
   58-input list (`reports/best_params.json`).
3. **Freeze** (`src/freeze_choices.py` → `models/frozen_choices.json`): input list, model file
   hash, calibration coefficients and cutoff were recorded and committed before 2015 was scored.
   Later scripts check against this file and stop if anything differs.
4. **Score 2015 once** (`src/final_evaluation.py`, `src/profit_cutoff.py`, `src/expected_profit.py`).
   No input or cutoff was changed afterwards, and results are reported even where worse.

### Cutoff

Same rule as before: approve if calibrated PD is below the cutoff that maximizes 2014 realized
profit. That gives **44%** (was 38%). The 2014 profit curve is nearly flat: every cutoff from
41% to 53% is within $0.1M of the best, so 44% is not a precise optimum.

### Caveat: 2015 was already seen

The input comparison used 2014 only. But 2015 results had already been viewed with the old
model, including the December 2015 shift in listing type, before this change was proposed.
The idea to look at Listing Type and State came partly from that review. So the 2015 results
below are a once-only score of frozen choices, but they are not a fully untouched test set.

## Results

Old = v1, 58 inputs. New = v2, 56 inputs. From `experiments/compare_v1_v2.py`.

| | v1 | v2 |
|---|---|---|
| 2014 AUC | 0.6823 | 0.6827 |
| 2015 AUC | 0.6882 | 0.6883 |
| 2015 calibration error (recalibrated) | 0.0122 | 0.0120 |
| Cutoff | 38% | 44% |
| 2015 approval rate | 99.0% | 99.8% |
| 2015 default rate among approved | 14.62% | 14.82% |
| 2015 profit vs. approving everyone | +$1.77M | **+$0.69M** |
| 2014 profit vs. approving everyone | +$0.21M | +$0.13M |

Ranking and calibration are unchanged. The profit gain on 2015 is lower, mainly because the
higher cutoff declines fewer applicants (0.2% vs. 1.0%). On 2015, a 33% cutoff would have earned
more, but choosing it would use the test set, so it is reported for reference only.

## Monitoring

Monitored: the 56 model inputs, plus listing type labeled "loan mix (not a model input)".
Each month lists every trigger that fired:

| Trigger | Alert | Warning |
|---|---|---|
| Score shift (PSI of predicted PD vs. 2014) | > 0.25 | > 0.10 |
| Model input shift (PSI of any model input) | > 0.25 | > 0.10 |
| Loan mix change (PSI of listing type, not a model input) | > 0.25 | > 0.10 |
| Calibration gap (actual − predicted default rate) | > 2 pts | > 1 pt |
| AUC drop vs. 2014 | > 0.02 | — |

December 2015 is still the only alert month. Its trigger is now labeled as a loan mix change
(listing type PSI 0.471), with a calibration warning (+1.9 pts). No model input passed 0.10 in
any month.

## Tests changed

| Test | Old | New | Why |
|---|---|---|---|
| `test_health`: `n_features` | 58 | 56 | Two inputs removed. |
| `test_predict_known_application`: PD | 0.1771 | 0.1587 | Model refit and recalibrated without the two inputs. Decision (approve) and top reason (loan purpose) unchanged. |
| CI `/predict` check | 0.1771 | 0.1587 | Same as above. |
| New: `test_removed_inputs_rejected` | — | 422 | The API rejects `addr_state` and `initial_list_status`. |
| New: `test_excluded_columns_never_reach_the_model` | — | — | `feature_lists` never returns excluded columns. |
| New: `test_model_matches_frozen_choices` | — | — | Model hash, inputs and cutoff match the frozen file. |
| `test_model_uses_no_pricing_or_outcome_columns` | — | adds the two inputs | They must not return. |

## Not yet updated

- The MLflow registry still holds v1 (`lending-club-pd` version 1).
- The Model performance, Fairness and Monitoring tabs have not been redesigned. They read the
  new result files, with minimal text fixes only.
