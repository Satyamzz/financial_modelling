# SINDy for Financial Volatility
## Detailed research report - latest stored results

**Report date:** 17 November 2026  
**Analysis vintage:** result artifacts last updated 16 November 2026  
**Data coverage:** 2 January 1990 to 23 October 2026  
**Market:** S&P 500 daily returns and CBOE VIX

## Executive summary

This project asks whether sparse identification of nonlinear dynamics (SINDy) can recover interpretable volatility dynamics and forecast realized volatility competitively against econometric, machine-learning, and linear-dynamics models. The latest stored outputs support a qualified answer. On the frozen 2020-2026 baseline test, SINDy produces strong one-day forecasts: its QLIKE is 0.00236, compared with 0.00329 for GARCH(1,1). The advantage is statistically significant in the stored Diebold-Mariano comparison. At five and 21 days, GARCH has lower QLIKE than SINDy. Across six alternative split designs, SINDy has lower one-day QLIKE in every split, while GARCH is usually better at five and 21 days.

The structural result is more nuanced than the forecasting result. For the project's 21-day rolling volatility target, the selected SINDy equation is sparse and dominated by volatility persistence with a smaller VIX term. It does not retain squared returns, the conventional GARCH shock channel. When the volatility window is shortened to five days or less, squared returns reappear in the selected equations. That pattern is consistent with smoothing diluting a single day's shock. This result is evidence about the chosen state, library, selection procedure, and sample, rather than a universal recovery guarantee.

SINDy does not clearly outperform a linear map on the one-step sigma identification diagnostic (RMSE 0.096 versus 0.0948 for the linear map). The short-horizon forecast results also show that Lasso, Ridge, and DMD perform very close to SINDy. The strongest case for SINDy here is therefore its interpretable equation and robust one-day performance, not a blanket claim that nonlinear discovery beats every benchmark at every horizon.

## 1. Research question and scope

The study has three related questions:

1. Can SINDy recover volatility-state dynamics that resemble familiar econometric mechanisms such as persistence and shock response?
2. Which discovered terms remain stable across historical regimes, noise levels, and volatility measurement windows?
3. How do SINDy forecasts compare with econometric, machine-learning, and linear-dynamics baselines in an out-of-sample walk-forward evaluation?

The analysis uses one market, the S&P 500, at daily frequency. The main state is `x_t = [r_t, sigma_t, v_t]`: daily log return, 21-day realized volatility, and VIX expressed in daily units. The frozen baseline split is training 1990-2015, validation 2016-2019, and test 2020 onward. The test intentionally includes the COVID crash and 2022 rate cycle. Alternative historical splits are used for robustness and are not substitutes for the frozen baseline.

## 2. Data coverage and basic properties

The data manifest records 9,271 S&P 500 observations and 9,301 VIX observations, each ending 23 October 2026. The source files are Yahoo Finance for the S&P 500 and an existing local VIX history file. The analysis report is dated 17 November, but stored observations stop on 23 October; no later market data are represented here.

| Series | Mean | Standard deviation | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Daily log return | 0.00034 | 0.01133 | -0.12765 | 0.10957 |
| 21-day realized volatility | 0.00969 | 0.00601 | 0.00219 | 0.06145 |
| VIX, daily units | 0.01223 | 0.00487 | 0.00576 | 0.05209 |

The series diagnostics show the familiar volatility features in this sample: return excess kurtosis is 8.9 and the Jarque-Bera test rejects normality; the autocorrelation of absolute returns is 0.243 at lag 1 and 0.226 at lag 21; return autocorrelation at lag 1 is -0.053. The correlation between returns and the next change in realized volatility is -0.098, consistent with a leverage pattern. Realized volatility and VIX correlate at 0.882, while mean VIX exceeds mean realized volatility by 0.00257 in daily units.

Augmented Dickey-Fuller tests reject a unit root at the 5% level for daily log returns (statistic -29.953), 21-day realized volatility (-10.586), and VIX (-7.330). The S&P close level is not stationary by this test (3.366; p=0.99), which is why the model state uses returns rather than the price level.

## 3. Methods

### 3.1 SINDy identification

The model uses discrete-time SINDy, fitting `x_(t+1) = Theta(x_t) Xi` on standardized states. The candidate library has 12 terms: constant, `r`, `sigma`, `vix`, `r^2`, `sigma^2`, `vix^2`, pairwise products, and two signed-magnitude terms (`r|r|` and `sigma|sigma|`). The return is included in the state so that `r^2` can play a role analogous to the GARCH innovation-square term.

Sparse supports are estimated with STLSQ and SR3. The workflow selects a sparsity threshold using a one-standard-error validation rule: among models whose validation RMSE is within one standard error of the minimum, it keeps the richer model. It then refits the active support with OLS and HAC standard errors and prunes terms whose absolute t-statistic is below 2.5. This final significance pruning matters because average one-step RMSE alone does not reliably distinguish a small real term from noise.

### 3.2 Forecast comparison

Forecasts use expanding training windows, quarterly model refits, daily forecast origins, and horizons of 1, 5, and 21 trading days. Standardization, regularization, and model selection are performed inside each fit window. The main evaluation target is the 21-day rolling realized volatility. Conditional-volatility models are mapped to this rolling target by combining the already realized part of the window with the iterated conditional-variance path for the remaining days. This avoids comparing a raw next-day conditional forecast with a smoothed multi-day target.

QLIKE is the primary loss because it is designed for volatility forecast evaluation and is less sensitive than squared error to large volatility observations. RMSE and MAE are also reported. Mincer-Zarnowitz (MZ) regressions summarize calibration through the slope and R-squared; a slope of one is a useful calibration reference. Diebold-Mariano (DM) tests use Newey-West HAC errors. For overlapping 21-day targets, the project uses a lag of horizon plus 20. Direction accuracy is included as a modest return-sign diagnostic, not as evidence of a viable trading strategy.

### 3.3 Benchmark models

The model set includes a volatility random walk, EWMA RiskMetrics with lambda 0.94, an AR model for sigma selected by BIC, GARCH(1,1), GJR-GARCH(1,1), Ridge and Lasso on the same SINDy feature library, Random Forest and XGBoost on raw features, DMD, and SINDy-STLSQ/SR3. The AR(sigma) and VAR lag orders are both selected as 6 by BIC. STATA benchmark forecasts were not run in the current environment and are not included.

## 4. Forecast results

### 4.1 One-day horizon

All listed models share 1,691 forecast observations on the baseline test. Lower QLIKE is better. The DM statistic is the stored comparison against GARCH(1,1); negative values indicate lower loss for the listed model under the project convention. Stars are reproduced from the summary table.

| Model | RMSE | MAE | QLIKE | MZ slope | MZ R2 | DM vs GARCH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lasso, SINDy library | 0.00080 | 0.00042 | 0.00231 | 1.0119 | 0.9877 | -4.64*** |
| DMD | 0.00081 | 0.00042 | 0.00232 | 1.0101 | 0.9873 | -4.58*** |
| Ridge, SINDy library | 0.00081 | 0.00042 | 0.00233 | 1.0067 | 0.9875 | -4.54*** |
| SINDy-SR3 | 0.00083 | 0.00041 | 0.00236 | 1.0167 | 0.9872 | -4.21*** |
| SINDy-STLSQ | 0.00083 | 0.00041 | 0.00236 | 1.0167 | 0.9872 | -4.21*** |
| AR(sigma) | 0.00081 | 0.00040 | 0.00240 | 0.9977 | 0.9874 | -4.02*** |
| Naive random walk | 0.00085 | 0.00040 | 0.00247 | 0.9929 | 0.9861 | -3.72*** |
| XGBoost | 0.00124 | 0.00052 | 0.00252 | 1.0983 | 0.9782 | -2.82*** |
| Random Forest | 0.00130 | 0.00051 | 0.00256 | 1.0629 | 0.9708 | -2.63*** |
| GJR-GARCH | 0.00089 | 0.00050 | 0.00304 | 0.9689 | 0.9866 | -3.11*** |
| GARCH(1,1) | 0.00089 | 0.00052 | 0.00329 | 0.9851 | 0.9862 | reference |
| EWMA(0.94) | 0.00092 | 0.00053 | 0.00339 | 0.9833 | 0.9853 | +2.70*** |

The strongest one-day QLIKE scores come from Lasso, DMD, Ridge, and then SINDy. The gap between them is small. Both SINDy implementations produce the same summary values, suggesting solver agreement for this forecast setup. Against GARCH, SINDy QLIKE is lower by about 28% (0.00236 versus 0.00329), while Lasso's is lower by about 30%. The reported MZ slopes for the best models are close to one, with high in-sample-to-evaluation R-squared values in this table. These calibration statistics do not remove the need to consider the highly persistent target or the forecast protocol when interpreting fit.

### 4.2 Five-day horizon

The compact baseline split table below compares SINDy with GARCH and the random-walk floor. The fuller split metrics file also reports that EWMA has QLIKE 0.012756, AR(sigma) 0.015918, and naive random walk 0.017231. At five days, GARCH QLIKE is 0.011721, while SINDy is 0.014131. Thus SINDy's forecast loss is about 21% higher than GARCH at this horizon.

| Model | RMSE | MAE | QLIKE |
| --- | ---: | ---: | ---: |
| GARCH(1,1) | 0.001903 | 0.001124 | 0.011721 |
| SINDy-STLSQ / SR3 | 0.002353 | 0.001286 | 0.014131 |
| EWMA(0.94) | 0.002024 | 0.001185 | 0.012756 |
| AR(sigma) | 0.002473 | 0.001333 | 0.015918 |
| Naive random walk | 0.002585 | 0.001382 | 0.017231 |

### 4.3 Twenty-one-day horizon

| Model | RMSE | MAE | QLIKE | MZ slope | MZ R2 | DM vs GARCH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge, SINDy library | 0.00638 | 0.00321 | 0.07964 | 0.6770 | 0.2736 | -1.02 (p=.305) |
| XGBoost | 0.00603 | 0.00314 | 0.08120 | 0.8064 | 0.3148 | -0.65 (p=.516) |
| Lasso, SINDy library | 0.00609 | 0.00313 | 0.08181 | 0.7897 | 0.3021 | -0.50 (p=.614) |
| Random Forest | 0.00615 | 0.00318 | 0.08368 | 0.7989 | 0.2851 | -0.26 (p=.794) |
| GARCH(1,1) | 0.00646 | 0.00368 | 0.08591 | 0.6385 | 0.2897 | reference |
| DMD | 0.00643 | 0.00340 | 0.08936 | 0.6554 | 0.2738 | +0.45 (p=.649) |
| AR(sigma) | 0.00658 | 0.00361 | 0.09303 | 0.6355 | 0.2408 | +1.79 (p=.073) |
| SINDy-STLSQ / SR3 | 0.00640 | 0.00337 | 0.09972 | 0.7135 | 0.2630 | +1.25 (p=.210) |
| EWMA(0.94) | 0.00707 | 0.00395 | 0.10428 | 0.5188 | 0.2451 | +2.17 (p=.030) |
| Naive random walk | 0.00743 | 0.00408 | 0.11884 | 0.4641 | 0.2162 | +3.46 (p<.001) |
| GJR-GARCH | 0.01003 | 0.00695 | 301186.25181 | 0.3387 | 0.3136 | +7.91 (p<.001) |

At 21 days, SINDy QLIKE is higher than GARCH's in the horizon-specific table and its DM statistic does not show a significant difference from GARCH (p=.210). Several non-SINDy models have lower QLIKE, but their MZ slopes remain well below one. The stored GJR-GARCH QLIKE is extreme and likely reflects a problematic forecast path or scaling issue; it should not be read as a representative GJR result without inspecting the underlying forecast series. The baseline split summary gives SINDy and GARCH QLIKE values of 0.100921 and 0.087364, respectively. Slight metric differences across summary artifacts indicate that the report preserves the specific values from their named tables; use the horizon-specific table for model-level comparisons and the split table for split robustness.

## 5. Discovered equations and term stability

### 5.1 Baseline volatility equation

In standardized coordinates, the selected baseline next-volatility equation is approximately:

`sigma_(t+1) = -0.008 + 0.9542 sigma_t + 0.0370 vix_t`.

The comparable VIX equation is approximately `vix_(t+1) = 0.0292 sigma_t + 0.9747 vix_t`. The return equation is reported as zero for the selected library terms in the equation table. These are standardized-coordinate coefficients; they are not directly interpretable as raw-unit elasticities. STLSQ and SR3 agree on the displayed sigma equation.

The term-by-term GARCH comparison labels the constant as an omega analogue and sigma persistence as a beta analogue. It does not recover the GARCH alpha shock term because the sigma equation's `r^2` coefficient is zero. VIX has no direct GARCH(1,1) counterpart and contributes a distinct implied-volatility state. The fitted GARCH(1,1) parameters are omega 0.000002, alpha 0.096236, beta 0.890969, with estimated persistence 0.987206. The reported half-life is 53.83 days. The GJR fit reports persistence 1.03 and a negative half-life; that estimate is nonstationary under the usual persistence interpretation and should be treated cautiously.

### 5.2 Stability across temporal splits

In six split designs, lagged sigma is included in the discovered volatility equation in 100% of cases, with mean standardized coefficient 0.9579 (standard deviation 0.0186; range 0.9430-0.9937). VIX is included in 83.3% of splits, with mean coefficient 0.0312 and standard deviation 0.0155. The intercept is included in 83.3%. The return, squared return, and other nonlinear library terms have zero inclusion in the split summary for the smoothed volatility equation.

Regime-by-regime stability results find sigma and VIX in every reported regime (1990s, dot-com, GFC, 2010s, and COVID+). A constant and `r*sigma` appear only in the COVID+ row. These regime rows are structural analysis, not model-selection folds. The pattern suggests persistence and implied volatility are the stable signals, with extra terms appearing in exceptional episodes.

### 5.3 Noise robustness

In the stored noise sensitivity table, the clean-data sigma equation has three active terms: constant -0.008, sigma 0.9542, and VIX 0.0370. With 5% injected noise, the equation has four active terms, sigma falls to 0.9435, and VIX rises to 0.0517. At 10% noise, five terms are active, including a sigma-squared coefficient 0.0425. At 20% noise, seven terms are active, with sigma 0.8258, VIX 0.1741, sigma-squared 0.1046, and a small r-squared term 0.0047. The increasing support size shows that noise can introduce spurious terms and shift coefficients; sparse support alone is not proof that every selected term is structural.

### 5.4 Volatility-window sensitivity

The unsmoothed-volatility experiment varies the realized-volatility window W over 1, 2, 3, 5, 10, and 21 days. The project interprets the positive `r^2` coefficient as the GARCH-like shock channel.

| Window | Sigma persistence coefficient | r-squared coefficient | VIX coefficient | r-squared selected? |
| ---: | ---: | ---: | ---: | --- |
| 1 day | -0.1374 | 0.0675 | 0.4464 | Yes |
| 2 days | 0.1543 | 0.1471 | 0.2814 | Yes |
| 3 days | 0.5352 | 0.0567 | 0.2070 | Yes |
| 5 days | 0.7782 | 0.0208 | 0.1203 | Yes |
| 10 days | 0.9124 | 0.0000 | 0.0601 | No |
| 21 days | 0.9544 | 0.0000 | 0.0369 | No |

The selected shock term disappears as smoothing grows beyond five days. The 1-day persistence coefficient is negative, and the 1-2 day coefficients are comparatively unstable; this is a sensitivity result, not a monotonic coefficient law. The leverage term `r|r|` was not recovered at any window. The model condition numbers also rise from 12.8 at W=1 to 49.8 at W=21, so comparisons of individual coefficients across windows should be made cautiously.

## 6. Forecast robustness across alternative splits

The next table reports the QLIKE ratio SINDy/GARCH. Values below one favor SINDy. The baseline test runs from 2 January 2020 through 23 October 2026 and contains 1,691 observations. Alternative splits include a GFC/post-GFC test, low-volatility validation years, pre-GFC, and 60/20/20 and 70/15/15 chronological partitions.

| Split | h=1 ratio | h=5 ratio | h=21 ratio |
| --- | ---: | ---: | ---: |
| Baseline, 2020-2026 | 0.698 | 1.206 | 1.155 |
| GFC and post-GFC, 2008-2019 | 0.692 | 1.176 | 1.057 |
| Low-volatility moderation, 2016-2019 | 0.692 | 1.117 | 1.214 |
| Pre-GFC, 2006-2007 | 0.851 | 1.059 | 0.895 |
| Chronological 60/20/20 | 0.674 | 1.193 | 1.179 |
| Chronological 70/15/15 | 0.704 | 1.340 | 1.178 |

The one-day advantage recurs across the six splits. At five days, every split has a ratio above one. At 21 days, SINDy wins only in the short pre-GFC split; it has higher QLIKE in the other five. This repeatable horizon pattern is stronger evidence than any single baseline test comparison, though the alternate splits overlap historically and should not be treated as independent replications.

## 7. Diagnostics and simulated dynamics

BDS tests reject independence at embedding dimensions 2 and 3 for raw returns, AR(5)-filtered returns, and GARCH(1,1)-filtered returns (all reported p-values 0.0001). This indicates remaining dependence in the filtered series, but does not by itself establish that the chosen SINDy feature library is the right model.

The project's diagnostic verdict says SINDy does not improve one-step sigma mapping over the best linear map: RMSE is 0.096 for SINDy and 0.0948 for the linear map, a 1.3% deterioration. For returns and VIX, the changes are small as well: SINDy improves return-map RMSE by 0.4% and worsens VIX-map RMSE by 0.5%. This qualifies the nonlinear-discovery claim: the value of SINDy is equation sparsity and interpretable structure, not a large one-step map RMSE gain.

The learned system's fixed point is approximately return 0.00031, daily sigma 0.00855 (13.6% annualized), and daily VIX 0.01205. The largest Jacobian eigenvalue magnitude is 0.9792, classified as locally stable and mean-reverting. Residual block resampling supplies stochastic innovations for simulation; diffusion itself is not identified by the current model.

| Moment | Simulated | Actual fit window |
| --- | ---: | ---: |
| Return kurtosis | 8.67782 | 9.08662 |
| Return skewness | -0.26867 | -0.27740 |
| ACF of absolute return, lag 1 | 0.23396 | 0.25009 |
| ACF of absolute return, lag 5 | 0.24004 | 0.32488 |
| ACF of absolute return, lag 21 | 0.00024 | 0.23373 |
| Mean sigma | 0.00945 | 0.00951 |
| 95th percentile sigma | 0.01822 | 0.01950 |

Simulation recovers the broad return distribution and volatility level reasonably in this comparison, but misses long-memory behavior: absolute-return autocorrelation is nearly zero by lag 21 in simulation versus 0.23373 in the observed fit window. The memoryless state is therefore a material limitation for long-horizon dynamics.

## 8. Machine-learning feature comparison and direction accuracy

In the one-day feature comparisons, sigma dominates every model's feature importance. Random Forest assigns 0.970 of its importance to current sigma; XGBoost assigns 0.647 to current sigma and 0.253 to lagged sigma. Lasso on the SINDy library assigns coefficient 0.949 to sigma and 0.041 to VIX, while the SINDy sigma equation uses 0.954 on sigma and 0.037 on VIX. Squared returns carry a small Lasso coefficient of 0.00109 and Ridge coefficient of 0.00117 in the forecasting fit, despite being absent from the significance-pruned discovery equation. Forecast regularization and structural term selection answer different questions.

SINDy-STLSQ and SR3 reach 54.35% direction accuracy across 1,691 forecasts, with a reported p-value of 0.0004 against a 50% coin-flip benchmark. DMD reaches 50.98% (p=.4223) and VAR reaches 49.32% (p=.5759). Direction accuracy is a secondary diagnostic here: it does not include transaction costs, position sizing, or a trading strategy evaluation.

## 9. Limitations and appropriate interpretation

1. **State memory:** the state has no explicit delay embedding, and simulated absolute-return autocorrelation decays too quickly at longer lags. HAVOK or another delay-coordinate approach is a natural extension.
2. **Drift only:** SINDy identifies a conditional-mean map. Residual block resampling supplies stochastic variation, but the diffusion term is not identified.
3. **Smoothed target:** a single-day shock is diluted by a 21-day rolling volatility target. The squared-return recovery at shorter windows supports this mechanism, but coefficient magnitudes and signs are sensitive at the shortest windows.
4. **Single asset and frequency:** evidence covers one US equity index at daily frequency. Cross-country and weekly tests are not included.
5. **Forecast artifact checks:** the stored GJR 21-day QLIKE is implausibly large and the GJR persistence exceeds one; these outputs require forecast-path inspection before drawing conclusions about GJR.
6. **No STATA run:** the STATA scripts exist, but their walk-forward forecasts were not produced in this environment.
7. **Data staleness:** the output is the latest stored analysis, not a live market update. Market data ends on 23 October 2026.

The results support using SINDy as an interpretable short-horizon volatility model and as a tool for probing how measurement choices alter recovered structure. They do not support replacing GARCH across all horizons, claiming reliable long-horizon volatility dynamics, or inferring a profitable return-direction strategy.

## 10. Reproducibility and source outputs

The analysis uses the repository's staged pipeline (`src/01_download.py` through `src/12_unsmoothed_vol.py`), with split dates frozen in `data/splits.json`. The report summarizes stored outputs and does not rerun the pipeline or download fresh observations. Key source tables are:

- Baseline forecast race: `results/tables/horse_race_main.md`, `horse_race_h1.md`, and `horse_race_h21.md`.
- Alternate splits: `results/tables/varying_splits_sindy_vs_garch.md`, `varying_splits_metrics.md`, and `varying_splits_term_summary.md`.
- Discovery and stability: `results/tables/sindy_equations_stlsq.md`, `sindy_vs_garch.md`, `regime_stability.md`, `noise_robustness.md`, and `unsmoothed_vs_smoothed_comparison.md`.
- Diagnostics and dynamics: `results/tables/adf_tests.md`, `bds_tests.md`, `skill_gap.md`, `fixed_point_stability.md`, and `simulated_vs_actual_moments.md`.
- Provenance and protocol: `data/manifest.json`, `data/splits.json`, and `README.md`.

*All findings in this report refer to the stored experiment outputs current to 16 November 2026. No market data after 23 October 2026 are included.*
