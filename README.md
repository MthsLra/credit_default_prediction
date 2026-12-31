# Mortgage default prediction

Predicts which mortgages will fall 90 or more days behind within two years, and tests the model the way a bank would: on later years, with checks on its probabilities, explanations and drift monitoring.

**Main result:** on loans from 2022 and 2023, opened once at the end, both models ranked risk well (AUC 0.78 to 0.79). LightGBM showed no clear advantage over a simple scorecard, so a lender could reasonably choose the scorecard.

![Results by year, with the final test years shaded](reports/final_test.png)

The [validation report](reports/validation_report.md) gives the full assessment, organized around OSFI Guideline E-23 on model risk. It uses a sample of 1.375 million US mortgages. [PLAN.md](PLAN.md) explains the design choices.

## Final test
The pass rules were written before the 2022 and 2023 results were opened. Both models passed all of them.

| | Scorecard | LightGBM | Credit score alone |
|---|---|---|---|
| AUC, 2022 loans | 0.776 | 0.778 | 0.764 |
| AUC, 2023 loans | 0.787 | 0.791 | 0.758 |
| Predicted default rate, 2022 (actual 1.79%) | 1.51% | 1.82% | |
| Predicted default rate, 2023 (actual 1.76%) | 1.70% | 2.16% | |

LightGBM's average AUC gain was 0.003 (95% interval −0.0004 to 0.0069, which includes zero). The sections below cover the earlier tests on 2005 to 2021 loans, which guided the design.

## Rolling tests, 2005 to 2021
Both models are tested on each origination year from 2005 to 2021. Each test trains only on loans whose two-year outcome was already known when that year began.

![Scorecard results by year](reports/scorecard_by_year.png)

- **The scorecard ranks risk well.** AUC is between 0.71 and 0.83, and beats the credit score alone in all 17 years.
- **Neither model foresees crises.** For 2007 loans the scorecard predicted a 1.1% default rate, and 4.9% defaulted. For 2019 it predicted 0.9%, against 4.6%.
- **The definition of default matters.** Most 2019 defaults were loans in forbearance, an agreed payment pause. Without them, the rate is 0.4%.

Full figures are in [reports/](reports/).

## Why LightGBM?
LightGBM builds many small decision trees, one after another, with each new tree correcting the errors left by the previous ones. The scorecard mostly adds up separate effects, such as so many points for the credit score and so many for the loan-to-value ratio. Trees can also learn combinations, such as a high loan-to-value ratio mattering more when the credit score is low. That often makes them more accurate on tabular data, but harder to explain. This part of the project asks whether the extra accuracy is worth the extra complexity. Both models are tested on the same loans, and LightGBM must follow common-sense rules, such as never raising the predicted risk because a credit score is higher. If the gain is small, the simpler scorecard may be the better choice for a bank.

![LightGBM's gain over the scorecard by year](reports/lightgbm_gain.png)

- **LightGBM ranks loans better on average.** Its AUC is 0.016 higher (95% interval 0.014 to 0.018), and clearly higher in 12 of the 17 years.
- **Most of the gain comes from 2010 to 2015.** Up to a third of loans in those years came from a government scheme for borrowers with little or no home equity. The scorecard had seen few or none of them, and LightGBM ranked them better.
- **Since 2016 the two are nearly tied.** The average gain is 0.003.
- **Its probabilities are no better.** The Brier score, which measures probability errors, is slightly worse.

## Can the probabilities be corrected?
Not reliably. Three standard corrections (a level shift, Platt scaling and isotonic regression) were fitted on the latest year whose outcomes were known, then tested on the next loans. **All three made the average error in the predicted default rate worse.**

![Predicted and actual default rates with each correction](reports/calibration_methods.png)

Outcomes take two years to arrive, so the latest known year is about three years old. The corrections carried the 2008 crisis into 2010 and 2011, when it was already over. The models are therefore left uncorrected, and drift needs to be watched directly. If loans in forbearance don't count as defaults, the corrections do help on average.

## Is the model useful for approvals?
- **It finds risky loans.** Refusing the riskiest 10% would have avoided 43% of defaults with LightGBM and 40% with the scorecard, averaged over the 17 years.
- **It matters most when losses are high.** Suppose a loan earns 1% if repaid and loses 25% on default, as in 2006 and 2007. For 2007 loans, LightGBM's cutoff approves 93% and cuts the overall loss from 0.43% to 0.17% of the money lent.
- **At average losses it adds nothing.** A default has cost about 10% of the loan on average. At that level, approving everyone does just as well, because these loans had already passed a lender's checks.

The 1% margin is an assumption. The loss figures come from the dataset, and only 28% of defaults since 1999 have a recorded loss so far.

## Why did a loan get its score?
SHAP values split each LightGBM prediction into the push from each input. The scorecard's points give the same kind of breakdown. This compares two invented borrowers:

![Reasons behind two example predictions](reports/explanation_examples.png)

Credit score matters most in both models. Among the 10% of loans LightGBM rates riskiest, the models agree on the main reason about 80% of the time.

## Could monitoring have warned us?
I replayed 2005 to 2021 as if live, with alert limits fixed in advance, and compared two signals.

![Early defaults and drift in predicted risk over time](reports/drift_timeline.png)

- **Watching early defaults works.** Comparing each month's new defaults with the number expected gave a warning in September 2007 and an alarm in January 2008. For COVID, the alarm came in June 2020, as soon as loans could be 90 days late.
- **It is much faster than waiting for final outcomes.** When a year's loans set off an alarm, it came 18 to 31 months before that year's two-year results were in. For LightGBM, 10 of 13 such alarms pointed the right way.
- **Watching the incoming loans gave no useful warning of either crisis.** The usual drift measure, PSI, stayed quiet on predicted risk through 2006 and 2007, and only just touched its warning limit in early 2019. It peaked in 2009, once the loans being made had already changed. The crises changed the economy more than the look of the loans.
- **Watching every input is too noisy.** In 65 of the 68 quarters, at least one input was in alarm.
- **Short spikes have local causes.** Nearly half the defaults in the late 2005 spike were in Louisiana, after Hurricane Katrina. Two thirds of those in late 2017 were in Florida, after Hurricane Irma.

This detects a crisis early, but does not predict one. [drift_by_year.csv](reports/drift_by_year.csv) has the details, and [drift_inputs.png](reports/drift_inputs.png) shows which inputs changed.

## Results by group
Results by region, purpose, first-time buyer status and credit score are in [segments.csv](reports/segments.csv). Allowing for each year's overall level, both models predict too many defaults for credit scores below 620 and for the Midwest.

## Run it
Requires Python 3.12.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Try the pipeline on invented loans:

```bash
python -m credit.synthetic --out data/synthetic/raw --first-year 2000
python -m credit.pipeline --raw data/synthetic/raw --work data/synthetic
python -m credit.backtest --table data/synthetic/model_table.parquet \
  --reports data/synthetic/reports --private data/synthetic/reports --test-years 2007 2008 --no-tracking
python -m credit.analysis --predictions data/synthetic/reports/predictions \
  --perf data/synthetic/perf --reports data/synthetic/reports
python -m credit.monitor --table data/synthetic/model_table.parquet \
  --predictions data/synthetic/reports/predictions --reports data/synthetic/reports
```

## Score a loan
The API serves the LightGBM model. It needs the real data first (see below), then:

```bash
python -m credit.registry --approve    # train, register and approve a version
uvicorn --factory credit.api:create_app --host 127.0.0.1
```

Open <http://127.0.0.1:8000/docs> to try it in the browser with an invented loan. An answer looks like this:

```json
{
  "request_id": "f37b9a0b-fc3e-4205-9177-95784fa9d3c8",
  "default_probability": 0.149,
  "main_reasons": [
    {"reason": "Credit score", "push": 1.4834},
    {"reason": "Home equity", "push": 0.7151},
    {"reason": "Debt-to-income", "push": 0.4063}
  ],
  "outside_training_range": [],
  "model_name": "mortgage-default",
  "model_version": "1"
}
```

- **Only an approved version is served.** Without `--approve`, a new version is registered but not used. Restart the API to pick up a newly approved one.
- **Every decision is logged first.** `data/decisions.jsonl` records the time, a hash of the inputs, the probability, the reasons and the model version. If the log can't be written, no score is returned.
- **Bad inputs are refused**, and values beyond anything seen in training are flagged.
- **It has no login.** Keep it on your own machine. It is a demonstration, not a lending tool.

## Use the real data
The data can't be included here because Freddie Mac's terms prohibit redistribution.

1. Register for free and find the sample files through the [dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset).
2. Put the `sample_YYYY.zip` files in `data/raw/` without unzipping them.
3. Run `python -m credit.pipeline` to build the modelling table, then `python -m credit.backtest` to run the yearly tests (about 5 minutes on an M1 Mac), then `python -m credit.analysis` and `python -m credit.monitor` (about 2 minutes) for the rest.

4. Run `python -m credit.final_test --reproduce` to confirm the published final results, and `python -m validation.recheck` to recompute the key figures with separate code (about 4 minutes together).

Results go to `reports/`. Everything under `data/` stays out of Git, including the scorecard's points tables.

## Limitations
- Neither model foresees crises, and one person both built and reviewed them.
- The loans are US mortgages, all of them approved. The data can't show how rejected applicants would have performed.
- The user guide lists no race, sex or age fields, so a full fairness audit isn't possible.
