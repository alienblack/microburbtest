# Opportunity-Adjusted Yield Metric

Task 1 of the Microburbs tech test asks for a new metric investors can use to triage Australian residential opportunities. This repo packages that work inside `analysis.ipynb`, supported by a lightweight Python script so results are reproducible without Jupyter.

## What the notebook does
1. **Load + sanity-check data** – trims `transactions.parquet` and `gnaf_prop.parquet` to the relevant columns and verifies the row counts.
2. **Clean + engineer features** – standardises suburb names, derives sale periods, price-per-sqm, and hedonic value gaps, deduplicates GNAF addresses, and limits the scope to the last three years.
3. **Suburb-level metrics** – aggregates current vs prior 12‑month windows to capture growth, turnover, stock depth, and quarter-on-quarter price volatility.
4. **Opportunity-Adjusted Yield score** – min-max scales the components (growth, liquidity, value gap, land depth, stability) and blends them via transparent weights.
5. **Property ranking + exports** – re-attaches the suburb score to every sale in the past 12 months, removes duplicates, saves `outputs/top_properties.csv`, and charts growth vs liquidity for storytelling.
6. **Written responses** – the final Markdown section answers every question from the brief (approach, findings, accuracy, tagline, assumptions, future work, etc.).

Each major code cell in the notebook is preceded/followed by Markdown describing what the cell is about to do and what you should see after running it, so reviewers can follow the narrative even without executing code.

## Data files
| File | Description |
| --- | --- |
| `transactions.parquet` | NSW property sales (attributes, sale dates, hedonic benchmark, optional yield column). |
| `gnaf_prop.parquet` | GNAF point data providing standardised addresses, suburbs, and lat/lon for stock estimation. |
| `cadastre.gpkg`, `roads.gpkg` | Parcel and road geometries. Included for completeness but not used directly (geospatial stack unavailable in this environment). |

## Quickstart
1. Install Python 3.11+ with `pandas`, `numpy`, `matplotlib`, `seaborn`, `pyarrow` (Anaconda already includes these).
2. Option A – **Notebook:** open `analysis.ipynb`, run all cells, and use the final Markdown answers for the written submission.
3. Option B – **Script:** run `python run_analysis.py` to rebuild every derived table and plot without Jupyter (useful in sandboxed environments). The script mirrors the notebook logic and writes outputs to `/outputs`.

## Outputs
After running either the notebook or script you should have:
- `outputs/suburb_leaderboard.csv` – suburb-level Opportunity-Adjusted Yield metrics.
- `outputs/top_properties.csv` – top 15 recent sales ranked by the suburb score.
- `outputs/growth_vs_liquidity.png` – scatter plot used for the public screenshot requirement.

## Submission checklist
- Upload this repo (or just `analysis.ipynb`) to a private host shared with `david@microburbs.com.au`.
- Paste the notebook code (e.g. export via `jupyter nbconvert --to script analysis.ipynb`).
- Host `outputs/growth_vs_liquidity.png` publicly and include that URL as the “screenshot”.
- Copy the prepared 40-word answers from the notebook’s final section into the submission form.

## Known constraints
- Only NSW data was supplied, so the Opportunity-Adjusted Yield story currently focuses on suburbs around Roseville where transaction density meets the scoring criteria.
- Missing rental/amenity inputs mean the composite score leans heavily on growth, turnover, and hedonic discounts; future work is outlined in the notebook if richer data becomes available.
