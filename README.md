# Mortgage default prediction

Predicts which mortgages will fall 90 or more days behind within two years, and tests the model the way a bank would: on later years, with calibrated probabilities, explanations and drift monitoring.

**Status:** the data pipeline and a baseline scorecard are done, using a sample of 1.375 million loans. A LightGBM model comes next. See [PLAN.md](PLAN.md) for the full plan.

## Results so far
The scorecard is tested on each origination year from 2005 to 2021. Each test trains only on loans whose two-year outcome was already known when that year began.

![Scorecard results by year](reports/scorecard_by_year.png)

- **It ranks risk well.** AUC is between 0.71 and 0.83, and beats the credit score alone in all 17 years.
- **It doesn't foresee crises.** For 2007 loans it predicted a 1.1% default rate, and 4.9% defaulted. For 2019 it predicted 0.9%, against 4.6%.
- **The definition of default matters.** Most 2019 defaults were loans in forbearance, an agreed payment pause. Without them, the rate is 0.4%.

Loans from 2022 on are held back for one final test. Full figures are in [scorecard_results.csv](reports/scorecard_results.csv).

## Run it
Requires Python 3.12.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Try the pipeline on invented loans:

```bash
python -m credit.synthetic --out data/synthetic/raw
python -m credit.pipeline --raw data/synthetic/raw --work data/synthetic
python -m credit.backtest --table data/synthetic/model_table.parquet \
  --reports data/synthetic/reports --private data/synthetic/reports --test-years 2006 2008
```

## Use the real data
The data can't be included here because Freddie Mac's terms prohibit redistribution.

1. Register for free and find the sample files through the [dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset).
2. Put the `sample_YYYY.zip` files in `data/raw/` without unzipping them.
3. Run `python -m credit.pipeline` to build the modelling table, then `python -m credit.backtest` to run the yearly tests.

Results go to `reports/`. Everything under `data/` stays out of Git, including the scorecard's points tables.

## Limitations
- The loans are US mortgages, all of them approved. The data can't show how rejected applicants would have performed.
- The user guide lists no race, sex or age fields, so a full fairness audit isn't possible.
