# Validation report: mortgage default model

**Models reviewed:** a logistic scorecard and a LightGBM model (`mortgage-default`, version 1)\
**Date:** December 31, 2026

## 1. Conclusion
**Both models rank mortgage risk well, and both passed the final test on 2022 and 2023 loans. LightGBM showed no clear advantage over the simpler scorecard.**

| Question | Answer |
|---|---|
| Is the ranking good? | Yes. Final AUC was 0.776 to 0.791, against 0.758 to 0.764 for the credit score alone. |
| Is LightGBM better than the scorecard? | Not clearly. Its final AUC was 0.003 higher on average (95% interval −0.0004 to 0.0069, which includes zero). |
| Can the predicted default rates be trusted? | In calm years, roughly. In a crisis, no: 4.9% of 2007 loans defaulted, against 1.1% to 1.2% predicted. |
| Would problems be noticed? | Yes, but only after they start. Tracking early defaults raised alarms in January 2008 and June 2020. |

**Recommendation**
- **Demonstration use:** acceptable for both models.
- **Real lending:** not approved. The open findings in section 9 would have to be closed first, including an independent review.
- **Choice of model:** a lender starting today should prefer the scorecard. It performs about as well on recent loans and is easier to explain and check. The demonstration API serves LightGBM to show explanations and monitoring on a more complex model.

**About this review.** One person built the models and wrote this report, so it is not an independent review. Its structure is informed by [OSFI Guideline E-23](https://www.osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027), which takes effect on May 1, 2027. It does not claim compliance.

## 2. Rationale
The models estimate the probability that a mortgage falls 90 or more days behind, or ends in a credit loss, within 24 months of its first payment. They use only information known when the loan is made.

The intended use is ranking new loans by risk and studying approval cutoffs. The models are not designed for pricing, capital, loss provisions or decisions about real applicants.

## 3. Data
**Source:** the sample files of the [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), about 50,000 US mortgages per origination year.

| Loans | Number |
|---|---|
| In the files, 1999 to 2026 | 1,375,000 |
| Usable for development, 1999 to 2021 | 1,140,619, with 16,311 defaults (1.4%) |
| Usable for the final test, 2022 and 2023 | 99,616, with 1,765 defaults (1.8%) |

From 1999 to 2021, 9,381 loans (0.8%) were left out because their outcome could not be established:
- 8,073 first appeared in the data after their 24 months had ended.
- 1,306 were removed for other reasons, such as defects or loan sales.
- 2 had a history that stopped early.

**Forbearance.** Loans in an agreed payment pause count as defaults when they are recorded as 90 or more days behind. This matters most for COVID: 2,081 of the 2,292 defaults among 2019 loans were in forbearance. Main results are therefore also given without them.

**Inputs.** The 15 inputs are credit score, loan-to-value, combined loan-to-value, debt-to-income, mortgage insurance, loan amount, term, number of units, more than one borrower, first-time buyer, occupancy, purpose, channel, property type and relief refinance. State is used only for analysis. The interest rate is left out because it already reflects the lender's view of risk. Adding it raised AUC by 0.003 in the rolling tests and gave no gain in the final test.

## 4. Development
- **Scorecard:** a logistic regression on grouped inputs, with points that add up to a score.
- **LightGBM:** many small decision trees built one after another. Predicted risk can't fall when, for example, loan-to-value rises.

**Training only used what was known at the time.** To test 2015 loans, for example, a model was trained only on loans whose 24 months had ended before 2015 began. Settings were tuned on the latest year available for training, never on the test year.

### Rolling tests, 2005 to 2021

| Average over 17 years | Scorecard | LightGBM |
|---|---|---|
| AUC | 0.784 | 0.801 |
| Defaults avoided by refusing the riskiest 10% | 40% | 43% |
| Brier score (lower is better) | 0.0155 | 0.0157 |

Both models beat the credit score alone in every year. LightGBM's AUC was clearly higher in 12 of the 17 years, but its lead since 2016 has averaged only about 0.003.

**Correcting the probabilities did not help.** A level shift, Platt scaling and isotonic regression all made the average error in the predicted default rate worse. They rely on outcomes that are about three years old, so they carried the 2008 crisis into the recovery. No correction is applied.

**Explanations are available for both models.** Credit score is the main driver. Among the 10% of loans LightGBM rates riskiest, the models agree on the main reason about 80% of the time.

## 5. Final test, 2022 and 2023
These two years were left out of all earlier results. The pass rules were written in [config.yaml](../config.yaml) before they were opened, and the test was run once.

![Results by year, with the final test years shaded](final_test.png)

| | 2022 scorecard | 2022 LightGBM | 2023 scorecard | 2023 LightGBM |
|---|---|---|---|---|
| AUC | 0.776 | 0.778 | 0.787 | 0.791 |
| 95% interval | 0.763 to 0.791 | 0.765 to 0.794 | 0.775 to 0.800 | 0.778 to 0.804 |
| AUC of credit score alone | 0.764 | 0.764 | 0.758 | 0.758 |
| Predicted default rate | 1.51% | 1.82% | 1.70% | 2.16% |
| Actual default rate | 1.79% | 1.79% | 1.76% | 1.76% |
| Actual / expected defaults | 1.18 | 0.98 | 1.03 | 0.82 |
| Defaults avoided by refusing the riskiest 10% | 37.5% | 35.8% | 37.8% | 39.7% |

| Rule set in advance | Result |
|---|---|
| AUC of at least 0.70 | Passed by both models in both years |
| AUC above the credit score alone | Passed by both models in both years |
| Actual / expected defaults between 0.5 and 2 | Passed by both models in both years |
| LightGBM's AUC not clearly below the scorecard's | Passed in both years and on average |

These rules are minimum standards. Passing them does not show that LightGBM is worth its extra complexity:
- **Ranking:** the AUC gain was 0.002 in 2022 and 0.004 in 2023, and both intervals include zero.
- **Probabilities:** LightGBM's Brier score was very slightly worse on average.
- **Without forbearance:** the scorecard's AUC was higher in both years, though not clearly. Both models then predict too many defaults, with actual / expected ratios of 0.70 to 0.73 for the scorecard and 0.55 to 0.61 for LightGBM.

**Which models were tested.** The served version 1 gives exactly the same predictions as the LightGBM model tested on 2022. The 2023 test used a model retrained on one more year of outcomes, so version 1 itself has not been tested on 2023 loans.

## 6. Checks by separate code
[recheck.py](../src/validation/recheck.py) recomputes the key figures without using any of the project's modelling code.

| Check | Result |
|---|---|
| Labels rebuilt from the raw files | 1,375,000 loans, no differences |
| Published metrics recomputed | 190 figures, all matching to rounding |
| Training used only outcomes known at the time | Correct for all 19 test years |
| Scorecard probabilities rebuilt from the points table | 49,907 loans, within 0.8% (points are rounded) |
| Loan IDs in published files | None |

This catches coding mistakes. It would not catch a wrong assumption shared by both pieces of code.

## 7. Deployment
The model is served by a local API as a demonstration. It is not in production.
- Only a version marked as approved is served.
- Each answer gives the probability, the main reasons and the model version.
- Each decision is logged before it is returned. If logging fails, no score is given.
- Invalid inputs are refused, and values outside the training range are flagged.
- There is no login, so it must stay on a private machine.

## 8. Monitoring
Alert limits were fixed before 2005 to 2021 was replayed as if live.

| Signal | Finding |
|---|---|
| Early defaults compared with the number expected | Useful. Alarms came 18 to 31 months before final outcomes, and 10 of LightGBM's 13 pointed the right way. |
| Drift in predicted risk (PSI) | Missed the build-up to 2008. It stayed quiet in 2006 and 2007 and only raised an alarm in 2009. |
| Drift in every input | Too noisy. At least one input was in alarm in 65 of 68 quarters. |

**Suggested actions**
- **Warning on early defaults:** check for local causes such as hurricanes, and for changes in the data.
- **Alarm on early defaults:** stop relying on the predicted probabilities, tighten cutoffs by judgment and review the model.
- **Input drift:** use it to investigate, not as an alarm on its own.

**Retirement.** Withdraw a version if it breaks a rule in section 5 or a tested replacement is approved. Keep its record and decision log.

## 9. Findings and limitations

| # | Finding | Importance | What it would take to close it |
|---|---|---|---|
| 1 | The review was not independent. | High | Review by someone who did not build the models |
| 2 | Neither model foresees crises. 2019 loans defaulted at 4.6%, against 0.9% to 1.0% predicted, mostly through forbearance. | High | Stress scenarios and a safety margin on top of the predictions |
| 3 | The loans are American, and all were approved. Nothing here shows how the models would do on Canadian loans or on applicants who were refused. | High | Tests on the lender's own applications |
| 4 | The data has no race, sex or age fields, so fairness could not be fully tested. | High | A fairness review using suitable data |
| 5 | LightGBM has no clear advantage on recent loans. | Medium | Use the scorecard, or show a gain that justifies the complexity |
| 6 | Allowing for each year's overall level, both models predict too many defaults for credit scores below 620 (actual / expected 0.77 to 0.80) and for the Midwest (0.83 to 0.85). | Medium | Investigate, and correct if it persists |
| 7 | The 1% margin used in the cutoff analysis is an assumption, and only 28% of defaults since 1999 have a recorded loss. | Medium | The lender's own margins and losses |
| 8 | Monitoring was replayed on past data only, and does not cover 2022 and later. | Medium | Run it on new loans as they arrive |
| 9 | The API has no login. | High if shared | Add access control |

## 10. Inventory entry
The fields follow Appendix 1 of Guideline E-23.

| Field | Entry |
|---|---|
| Model ID | `mortgage-default` |
| Name and description | Mortgage default model. Estimates the probability of default within 24 months, with the main reasons. |
| Risk rating | High if used for lending, because it would directly affect customers. Low as a demonstration. |
| Owner | Project author |
| Developer | Project author |
| Origin | Developed for this project |
| Version | 1 (LightGBM, trained on 1,036,788 loans with outcomes known before January 2022) |
| Date deployed to production | Not in production |
| Reviewer | Project author; no independent reviewer |
| Approver | Project author, for demonstration only |
| Dependencies | Python 3.12, DuckDB, LightGBM, MLflow, FastAPI |
| Data sources | Freddie Mac Single-Family Loan-Level Dataset, sample files |
| Approved uses | Demonstration and study |
| Limitations | See section 9. Not for decisions about real applicants. |
| Last review | December 31, 2026 |
| Monitoring status | Replayed on 2005 to 2021; not running live |
| Next review | When all 2024 loans have 24 months of history, or before any new use |

## 11. Reproducing the results
With the data in place, as described in the [README](../README.md#use-the-real-data):

```bash
python -m credit.final_test --reproduce   # confirms the published final results
python -m validation.recheck              # repeats the checks in section 6
```

Full figures: [final results](final_test_results.csv), [comparison](final_test_comparison.csv), [rules](final_test_rules.csv), [checks](validation_checks.csv).
