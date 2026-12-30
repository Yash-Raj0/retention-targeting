# Retention targeting on UCI Online Retail II

Live app: https://retention-targeting-nctdrxvdebxmtsusalmnry.streamlit.app/

## Run
    pip install -r requirements-dev.txt
    python -m src.run path/to/online_retail_II.xlsx
    python -m pytest
    streamlit run app/app.py

## Cleaning (reports/data_quality.csv)
1,067,371 raw rows = 805,828 kept + 261,543 removed. Raw revenue GBP 19,287,251 = kept 16,411,917 + removed 2,875,334.
- Missing Customer ID: removed, since they cannot be targeted.
- Cancellations: kept as negative rows, netted from the date they happen.
- Wholesale buyers: kept; top 1% flagged, model inputs log-transformed.
- Several countries: most frequent country in the customer table; country count and latest country as features.
- Q4 seasonality: not modelled. Churn in the final window (49%) is far below the earlier two (63-64%).

## Backtest
Cutoffs 2010-12-15, 2011-03-15, 2011-06-13, 2011-09-11, each with a 90-day label window. Each test cutoff trains on all earlier ones.
Active: at least one purchase in the previous 365 days. Churn: no purchase in the next 90 days.
Leakage check: features use only rows dated before the cutoff. The unit test adds future rows (including a late cancellation) and requires identical features.
An order cancelled after the cutoff still counts as it was known on the cutoff date.

## Results (reports/metrics.csv)
| Test cutoff | PR-AUC recency / model | ROC-AUC | Brier |
|---|---|---|---|
| 2011-03-15 | 0.784 / 0.822 | 0.717 / 0.771 | 0.225 / 0.189 |
| 2011-06-13 | 0.826 / 0.858 | 0.749 / 0.794 | 0.198 / 0.170 |
| 2011-09-11 | 0.660 / 0.725 | 0.708 / 0.757 | 0.257 / 0.222 |

Net profit at a top-10% budget (USD): C earns 7,267 / 15,203 / 7,101. A and B lose almost the whole budget in every window.
A and B pick long-inactive customers whose last-90-day spend is zero, so there is nothing to save under this spend definition.

## Recommendation
Use policy C, the expected-value ranking. On the latest test window it returns about $7,100 net on $6,450 spent, under the assumed 25% save rate and 30% margin. The biggest risk is that the save rate is an assumption that has not been tested, so run a holdout experiment before scaling.

## Limitations
- Profit is simulated from actual churn and an assumed save rate; it does not measure the effect of an offer.
- 1 GBP = 1.27 USD is an assumed rate.
- Duplicate lines within an invoice are kept, as they may be real repeat scans.
- Policy C ignores customers with no spend in the last 90 days.
