# OFI model comparison

Evaluation uses the official FI-2010 NoAuction / Z-score / anchored CV fold 1 test file (38,396 next-sample observations). Models are fit on the first 85% of the official training fold; its final 15% selects the SINDy sparsity threshold. The official test fold is evaluated once.

QLIKE is omitted because the target is a signed mid-price change. Diebold-Mariano tests compare squared-error losses with Newey-West HAC lag 20; a negative statistic means the row model has lower loss than its named benchmark. Direction accuracy uses only test samples where the mid-price moved (25.9% of observations).

| model                |   n_test |      RMSE |         MAE |   R2_vs_test_mean |   RMSE_skill_vs_train_mean |   direction_accuracy_moving |   moving_sample_share |   nonzero_prediction_share |   DM_vs_Zero change_squared_loss |   DM_vs_Zero change_p |   DM_vs_Linear OFI (current)_squared_loss |   DM_vs_Linear OFI (current)_p |
|:---------------------|---------:|----------:|------------:|------------------:|---------------------------:|----------------------------:|----------------------:|---------------------------:|---------------------------------:|----------------------:|------------------------------------------:|-------------------------------:|
| SINDy                |    38396 | 0.0140926 | 0.000319893 |      -2.49854e-06 |               -1.23619e-06 |                    0        |              0.258803 |                    0       |                         0        |           1           |                                 -0.711522 |                    0.476761    |
| Zero change          |    38396 | 0.0140926 | 0.000319893 |      -2.49854e-06 |               -1.23619e-06 |                    0        |              0.258803 |                    0       |                       nan        |         nan           |                                 -0.711522 |                    0.476761    |
| Linear OFI (current) |    38396 | 0.0140927 | 0.00035322  |      -1.61803e-05 |               -8.07704e-06 |                    0.440173 |              0.258803 |                    1       |                         0.711522 |           0.476761    |                                nan        |                  nan           |
| Extra Trees          |    38396 | 0.0144003 | 0.000726555 |      -0.0441403   |               -0.0218318   |                    0.614773 |              0.258803 |                    1       |                         6.36585  |           1.94215e-10 |                                  6.36365  |                    1.97018e-10 |
| HistGradientBoosting |    38396 | 0.0152462 | 0.00110426  |      -0.170426    |               -0.0818623   |                    0.592432 |              0.258803 |                    1       |                         5.67525  |           1.3849e-08  |                                  5.67482  |                    1.38832e-08 |
| Random Forest        |    38396 | 0.015358  | 0.000731886 |      -0.187649    |               -0.0897931   |                    0.613062 |              0.258803 |                    0.99974 |                         4.56343  |           5.03249e-06 |                                  4.56312  |                    5.03992e-06 |
| XGBoost              |    38396 | 0.017385  | 0.000969987 |      -0.521834    |               -0.233626    |                    0.58569  |              0.258803 |                    1       |                         3.69738  |           0.000217835 |                                  3.69729  |                    0.000217916 |

## Figures

- `figures/ofi_model_comparison.png`: test RMSE and sign accuracy on moving samples.
- `figures/ofi_cumulative_loss_advantage.png`: cumulative squared-error reduction relative to the zero-change baseline; positive is better.
- `figures/ofi_forecast_trace.png`: actual changes and selected model forecasts for the first 1,000 test samples.

SINDy selected an all-zero equation in this run. Its forecast is therefore the zero-change baseline; this is useful evidence about the current identified model, not a directional forecasting success. See the CSVs for aligned predictions and complete DM results.
