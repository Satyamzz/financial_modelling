# Initial FI-2010 OFI–SINDy experiment

## Question

Does current best-quote order-flow imbalance help identify a sparse equation for the next sampled mid-price change?

## Data and setup

- FI-2010 public normalized limit-order-book data: five Finnish equities over ten trading days; this run uses the **NoAuction, Z-score, anchored CV fold 1** train/test files.
- Training file: 39,511 samples. The first 33,584 train SINDy; the last 5,927 select the STLSQ threshold. The official test fold contains 38,396 samples.
- The data release is normalized. OFI is therefore a best-quote **proxy** computed from consecutive snapshots, not exact message-level share flow. No second-by-second cadence is inferred.
- State: standardized `[OFI, top-queue imbalance, spread proxy, recent absolute mid-price change]`. Target: next-snapshot mid-price change. Library: constant, linear, square, and pairwise product terms. The linear comparison uses OFI only. The zero-change predictor is included because the target is sparse.

## Held-out result

| Model | RMSE | MAE | Direction accuracy on moving samples |
|---|---:|---:|---:|
| SINDy | 0.01409260 | 0.00031989 | 0.0% |
| Zero-change predictor | 0.01409260 | 0.00031989 | 0.0% |
| Linear OFI only | 0.01409270 | 0.00035322 | 44.0% |

About **74.1%** of test next-snapshot changes are exactly zero. Validation selected λ = 0.00886 and the identified SINDy equation has **zero active terms**. The model collapses to the zero-change predictor. Its 74.1% all-sample sign score is just the stationary share; it is 0% on moving samples. This is a useful negative result: one-step conditional-mean SINDy with this normalized proxy and fold does not recover a useful price-response law. The OFI-only linear model is also weak (44.0% direction on movers, close to chance).

## Interpretation and next experiment

This pilot does not support a claim that OFI predicts price changes or that it is tradable. The next research improvement should target a less zero-inflated object (for example a 10-event cumulative mid-price change or move/stay classification), retain event-time ordering, and repeat across all anchored folds and stocks. Compare OFI against queue imbalance and a zero/stationarity baseline, then check whether discovered terms remain selected across folds. That cross-fold stability analysis would be a substantive extension beyond simply running SINDy once.

## References

- Ntakaris et al., [Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods](https://arxiv.org/abs/1705.03233).
- Official [Etsin FI-2010 dataset record](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649), CC BY 4.0.
- OFI definition follows the best-quote event contribution in Cont, Kukanov & Stoikov (2014), *The Price Impact of Order Book Events*, https://doi.org/10.1093/jjfinec/nbt003. Here it is evaluated on normalized snapshots.
