# Mortgage default prediction

Predicts which mortgages will fall 90 or more days behind within two years, and tests the model the way a bank would: on later years, with calibrated probabilities, explanations and drift monitoring.

**Status:** the data pipeline is built and has run on the full sample: 1.375 million loans made from 1999 to 2026. There are no model results yet. See [PLAN.md](PLAN.md) for the full plan.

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
```

## Use the real data
The data can't be included here because Freddie Mac's terms prohibit redistribution.

1. Register for free and find the sample files through the [dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset).
2. Put the `sample_YYYY.zip` files in `data/raw/` without unzipping them.
3. Run `python -m credit.pipeline`.

This writes `data/model_table.parquet`, plus a summary and chart of default rates by year in `data/reports/`. Git ignores everything under `data/`.

## Limitations
- The loans are US mortgages, all of them approved. The data can't show how rejected applicants would have performed.
- The user guide lists no race, sex or age fields, so a full fairness audit isn't possible.
