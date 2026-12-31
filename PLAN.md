# Project plan: mortgage default model, validated like a bank model

## Goal
Predict which mortgages will fall seriously behind within two years, then test the model the way a bank would: on later years, with calibrated probabilities, explanations, drift monitoring and a written validation.

**Outcome:** a tested pipeline, two compared models, a scoring API, drift monitoring and a validation report organized around [OSFI Guideline E-23](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027) (effective May 1, 2027).

## Decisions
| Topic | Choice |
|---|---|
| Data | [Freddie Mac loan-level dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), **sample** files: 50,000 loans per full year, from 1999 |
| Target | 90+ days late, or a credit-loss exit, within 24 months of first payment |
| Models | Logistic scorecard (WOE bins) vs LightGBM with monotonic constraints |
| Testing | Rolling, time-based; never a random split |
| Stack | Python 3.12, DuckDB + Parquet, scikit-learn, LightGBM, SHAP, MLflow, FastAPI, pytest, GitHub Actions |
| Not included | Public web demo, neural network, survival model |

## Repo layout
```
sql/            staging, labels, features, data checks
src/credit/     schema.py  ingest.py  pipeline.py  synthetic.py  splits.py  scorecard.py
                gbm.py  backtest.py  evaluate.py  calibrate.py  decide.py  explain.py
                analysis.py  monitor.py  final_test.py  registry.py  api.py
src/validation/ separate checks that do not reuse the training code
tests/          unit tests on small invented loans
reports/        validation report, charts (aggregates only)
config.yaml     dates, folds, constraints, thresholds, seeds
data/           git-ignored
```

## Rules that protect the results
**Label**
- Default = 90+ days delinquent, or a zero-balance code for third-party sale, short sale/charge-off or REO, inside the window.
- Loans prepaid inside the window without default count as non-default.
- Loans removed for other reasons (such as defects or loan sales) before the window ends are excluded and counted in the report.
- Loans without a full 24-month window are excluded, as are loans that first appear in the data after their window has ended.

**Leakage**
- Use only fields known at origination. Check each against the user guide, including any that may be updated later, such as servicer name.
- Exclude loan ID and postal code. Use state for segment analysis, not as a feature.
- Leave interest rate out of the main model because it already reflects the lender's view of risk. Report one comparison with it included.

**Time splits**
- For each test year, train only on loans whose 24-month window closed before that year began. This leaves a gap of roughly two to three years.
- Tune and calibrate on the latest eligible training loans, never on test loans.
- Rolling test years: 2005 to 2021. Final holdout: 2022 and 2023, opened once at the end.

**COVID**
- Payment pauses can appear as delinquency. Report affected loans separately, and test a label that excludes them if the data identifies them reliably.

## Roadmap
Each milestone ends in a working, committed state.

**M0. Data access and setup**
- Register with Freddie Mac's Clarity site and download the sample files manually. The site's terms restrict automated access.
- Start with two or three years, and check file sizes against free disk space before downloading the rest.
- Set up the repo, environment, tests and CI.

**M1. Data pipeline**
- Convert one year at a time to Parquet with DuckDB, then build labels and features in SQL.
- Checks: unique loans, valid ranges, "not available" codes turned into nulls, expected row counts.
- *Done when:* one command builds the modelling table, and default rate by year is plotted and looks plausible.

**M2. Scorecard end to end**
- Build WOE bins, logistic regression and points scaling, then run the rolling tests.
- Metrics: PR-AUC, AUC/Gini, KS, Brier score, calibration slope and curve, each with bootstrap intervals.
- *Done when:* there is one results table by test year, reproducible from config.

**M3. LightGBM challenger**
- Monotonic constraints on fields with a clear direction, such as credit score, LTV and DTI.
- Small tuning budget, tracked in MLflow. Compare with the scorecard on the same folds.
- Keep natural class proportions. Do not oversample, because it distorts probabilities.
- *Done when:* the gain over the scorecard is reported with uncertainty, even if it is small.

**M4. Calibration, cutoff and explanations**
- Compare Platt and isotonic calibration on the calibration set.
- Simulate an approval cutoff using stated loss and margin assumptions, with a sensitivity table.
- Produce SHAP reasons for LightGBM and points-based reasons for the scorecard.
- Compare performance by region, first-time buyer status, loan purpose and credit score band.

**M5. Drift monitoring**
- Replay loans year by year. Track PSI for inputs and scores, and calibration once outcomes are known.
- Set alert thresholds before looking at 2008 and COVID, then report which alerts fired, when, and how late.
- *Done when:* the report separates early warnings (inputs) from delayed ones (outcomes).

**M6. Scoring API**
- `POST /score` returns default probability, main reasons and model version. `GET /health` reports status.
- Validate inputs and log each decision with a timestamp, input hash and model version.
- Load the chosen model from the MLflow registry.

**M7. Validation report and release**
- Sections follow E-23: rationale, data, development, review, deployment, monitoring, limitations, and an inventory entry.
- `src/validation/` recomputes labels and key metrics separately. State plainly that one person did both roles, so this is not a true independent review.
- Open the final holdout once and report the result as it is.
- README: problem, main result, one chart, how to run it, limitations.

## Limitations to state in the README
- US mortgages, not Canadian ones.
- Approved loans only, so the cutoff analysis cannot show how rejected applicants would have performed.
- No race, sex or age fields seen in the guide, so no full fairness audit. Confirm against the file layout.
- The structure is informed by E-23. It is not a claim of compliance.

## Data terms
- Never commit raw data, loan-level outputs or real example rows. Use invented loans in tests and docs.
- Publish code and aggregate results for noncommercial purposes, and link to Freddie Mac for the data.
- Do not publish trained model files until the current terms have been rechecked.

## Verification
- `pytest`: label edge cases (default in month 24 vs 25, prepayment, short history), no training label known after the test start, monotonic predictions, API input errors.
- Leakage check: fail if any feature is outside the approved origination list, and investigate any suspiciously high AUC.
- CI runs the whole pipeline on invented data.
- Reproducibility: a clean rebuild from config gives the same metrics table.
- API: score an invented loan and confirm the result matches the offline pipeline.
