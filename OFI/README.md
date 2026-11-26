# SINDy on Order Flow Imbalance (OFI)

This is the OFI companion project in the top-level `OFI/` directory. The
shared pinned Python environment and dependency file are in the repository
root; the volatility project and reusable SINDy core are in `vol/`.

This companion experiment applies the project's discrete-time SINDy approach to the FI-2010 limit-order-book benchmark. It asks whether best-quote order-flow imbalance (OFI) helps explain the next sampled mid-price movement, and compares the sparse model with an OFI-only linear baseline.

## Data and comparability

FI-2010 contains normalized limit-order-book snapshots for five Finnish equities over ten trading days. It is a separate, high-frequency order-book dataset; it is **not** the S&P 500/VIX daily series in the parent project. Its released benchmark files are sampled/normalized snapshots rather than full timestamped exchange messages. Accordingly, the OFI below is a snapshot-to-snapshot proxy, and observations are indexed by sample/event order, not seconds. Do not interpret it as a live signal or compare numerical volatility levels across datasets.

The official Etsin record lists the dataset as Open and CC BY 4.0: <https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649>. Cite Ntakaris et al. (2018), *Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods*, https://arxiv.org/abs/1705.03233.

## Run

Download the public ZIP from the Etsin record's **Data** tab and place it at `OFI/data/raw/fi2010.zip`; extract it under `OFI/data/raw/fi2010/`. Then run from the repository root:

```powershell
.venv\Scripts\python OFI\run_ofi_sindy.py
```

The downloaded Etsin package wraps a second ZIP. The inner archive is stored as `OFI/data/raw/benchmark_datasets.zip`; its full contents expand to roughly 31.8 GB, so this run reads only the **NoAuction / Z-score / anchored CV fold 1** train/test pair without extracting the full benchmark. FI-2010's text files are feature-major (LOB features then labels); the script uses the first 40 features and the documented per-level ordering (ask price, ask size, bid price, bid size). It fits on the official training fold, reserves its final 15% for threshold selection, and evaluates once on the corresponding official test fold.

Because the public feature release is normalized and does not expose exchange message types or usable timestamps in the selected matrices, the feature is a **best-quote OFI proxy**, and this experiment does not claim seconds-level timing or exact share quantities.

Outputs go to `OFI/results/`: `summary.json`, `equations.csv`, and `predictions.csv`.

## Model comparison and figures

To compare SINDy with machine-learning methods and the existing linear OFI and
zero-change baselines on the same official test fold, run:

```powershell
.venv\Scripts\python.exe OFI\compare_ofi.py
```

This writes `model_comparison.csv`, aligned test forecasts in
`model_predictions.csv`, and three figures under `OFI/results/figures/`. It reports
RMSE, MAE, out-of-sample R-squared, RMSE skill against a training-mean forecast,
and direction accuracy only on samples where the mid-price actually moves.
Diebold-Mariano comparisons use squared-error loss with Newey-West HAC lag 20;
negative statistics mean the named model has lower loss than the benchmark.
QLIKE is not reported because the target is a signed mid-price change, rather
than a positive volatility forecast. The test fold is evaluated once, while
ML models and the current baselines use the same first 85% of the official
training fold as SINDy; the remaining 15% is reserved for SINDy threshold
selection.

## Method

For adjacent snapshots, compute the Cont-style best-quote OFI contribution from changes in best bid/ask prices and displayed sizes. Fit `Δ midprice` one sample ahead with a sparse polynomial library over standardized `[OFI, queue imbalance, spread, recent absolute return]`. Split chronologically within the official training file (first 85% fitting, last 15% validation), select the threshold on validation, then evaluate on the untouched official test fold. The comparison includes tree-based ML baselines, the one-variable linear OFI baseline, and a zero-change floor. It reports RMSE, MAE, direction accuracy on moving cases, and HAC Diebold-Mariano tests on squared error. This is an exploratory identification exercise, not evidence of causal impact or trading profitability.
