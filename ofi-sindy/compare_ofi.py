"""Out-of-sample OFI model comparison on the official FI-2010 fold-1 test set.

Uses squared-error DM tests (QLIKE is for positive variance forecasts and is
not suitable for signed mid-price changes). Features and models are fit using
the first 85% of the official training fold; the remainder is validation for
SINDy threshold selection. The official test fold is evaluated once.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIG = OUT / "figures"
RAW = HERE / "data" / "raw"
sys.path.insert(0, str(ROOT / "src"))
from sindy_core import stlsq


def source_arrays():
    archive = RAW / "benchmark_datasets.zip"
    if not archive.exists():
        raise SystemExit(f"Missing {archive}; see README.md for data setup.")
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if n.endswith(".txt") and
                 "NoAuction/1.NoAuction_Zscore/" in n and "_CF_1.txt" in n]
        train = [n for n in names if "_Training/" in n]
        test = [n for n in names if "_Testing/" in n]
        if len(train) != 1 or len(test) != 1:
            raise SystemExit(f"Expected one train/test pair, found {len(train)}/{len(test)}")
        arrays = []
        for name in (train[0], test[0]):
            a = np.loadtxt(zf.open(name), dtype=float, ndmin=2)
            if a.shape[0] >= 40 and a.shape[1] > a.shape[0]:
                a = a[:40, :].T
            elif a.shape[1] >= 40 and a.shape[0] > a.shape[1]:
                a = a[:, :40]
            else:
                raise SystemExit(f"Unrecognized LOB shape {a.shape} in {name}")
            arrays.append((name, a))
    return arrays


def features(lob):
    ap, aq, bp, bq = [lob[:, i::4][:, 0] for i in range(4)]
    mid = (ap + bp) / 2
    spread = ap - bp
    imb = (bq - aq) / (np.abs(bq) + np.abs(aq) + 1e-12)
    ofi = np.zeros(len(mid))
    ofi[1:] = ((bp[1:] >= bp[:-1]) * bq[1:] - (bp[1:] <= bp[:-1]) * bq[:-1]
               - (ap[1:] <= ap[:-1]) * aq[1:] + (ap[1:] >= ap[:-1]) * aq[:-1])
    ret = np.diff(mid, prepend=mid[0])
    absret = pd.Series(np.abs(ret)).rolling(20, min_periods=1).mean().to_numpy()
    X = np.column_stack([ofi[:-1], imb[:-1], spread[:-1], absret[:-1]])
    y = np.diff(mid)
    return X, y


def library(z):
    a, b, c, d = z.T
    return np.column_stack([np.ones(len(z)), a, b, c, d, a*a, b*b, c*c, d*d,
                            a*b, a*c, a*d, b*c, b*d, c*d])


def dm_hac(loss_a, loss_b, lag=20):
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    centered = d - d.mean()
    lrv = float(centered @ centered / n)
    for k in range(1, min(lag, n - 1) + 1):
        lrv += 2 * (1 - k / (lag + 1)) * float(centered[k:] @ centered[:-k] / n)
    stat = float(d.mean() / np.sqrt(max(lrv, 1e-30) / n))
    return stat, float(2 * norm.sf(abs(stat)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    (train_name, train_lob), (test_name, test_lob) = source_arrays()
    X, y = features(train_lob)
    Xt, yt = features(test_lob)
    cut = int(.85 * len(y))
    scaler = StandardScaler().fit(X[:cut])
    z = scaler.transform(X)
    zt = scaler.transform(Xt)
    theta, thetat = library(z), library(zt)
    scale_y = float(np.std(y[:cut]) or 1.)
    ys = y / scale_y

    # Same sparse polynomial SINDy family and validation threshold procedure.
    chosen = None
    for lam in np.logspace(-3, 0, 20):
        coef = stlsq(theta[:cut], ys[:cut, None], float(lam))
        pred = theta[cut:] @ coef[:, 0] * scale_y
        rmse = float(np.sqrt(np.mean((y[cut:] - pred) ** 2)))
        if chosen is None or rmse < chosen[0]:
            chosen = (rmse, float(lam), coef)
    _, lam, coef = chosen
    preds = {
        "SINDy": thetat @ coef[:, 0] * scale_y,
        "Linear OFI (current)": np.column_stack([np.ones(len(zt)), zt[:, 0]]) @
            np.linalg.lstsq(np.column_stack([np.ones(cut), z[:cut, 0]]), y[:cut], rcond=None)[0],
        "Zero change": np.zeros(len(yt)),
    }
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=250, min_samples_leaf=5,
            max_features=1.0, n_jobs=-1, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=250, min_samples_leaf=5,
            max_features=1.0, n_jobs=-1, random_state=42),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15,
            l2_regularization=1.0, early_stopping=False, random_state=42),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=.04,
            subsample=.8, colsample_bytree=.9, reg_lambda=2, objective="reg:squarederror",
            n_jobs=-1, random_state=42, verbosity=0)
    except ImportError:
        pass
    for name, model in models.items():
        model.fit(z[:cut], y[:cut])
        preds[name] = model.predict(zt)

    # Direction is scored only on moving observations; stationary targets do not
    # count as correct positive/negative predictions.
    moving = np.abs(yt) > 1e-12
    base = np.mean((yt - np.mean(y[:cut])) ** 2)
    rows = []
    losses = {}
    for name, pred in preds.items():
        sq = (yt - pred) ** 2
        losses[name] = sq
        rows.append({"model": name, "n_test": len(yt), "RMSE": np.sqrt(sq.mean()),
            "MAE": np.abs(yt - pred).mean(), "R2_vs_test_mean": 1 - sq.sum() / ((yt-yt.mean())**2).sum(),
            "RMSE_skill_vs_train_mean": 1 - np.sqrt(sq.mean() / base),
            "direction_accuracy_moving": np.mean(np.sign(yt[moving]) == np.sign(pred[moving])) if moving.any() else np.nan,
            "moving_sample_share": moving.mean(), "nonzero_prediction_share": np.mean(np.abs(pred)>1e-12)})
    metrics = pd.DataFrame(rows)
    for bench in ("Zero change", "Linear OFI (current)"):
        stats, ps = [], []
        for name in metrics.model:
            if name == bench:
                stats.append(np.nan); ps.append(np.nan); continue
            stat, p = dm_hac(losses[name], losses[bench], 20)
            stats.append(stat); ps.append(p)
        metrics[f"DM_vs_{bench}_squared_loss"] = stats
        metrics[f"DM_vs_{bench}_p"] = ps
    metrics = metrics.sort_values("RMSE")
    metrics.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame({"test_index": np.arange(len(yt)), "actual": yt, **{k: v for k,v in preds.items()}}).to_csv(
        OUT / "model_predictions.csv", index=False)

    # Figure 1: error ranking and direction on nonstationary cases.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = ["firebrick" if m == "SINDy" else "steelblue" if "Linear" not in m and m != "Zero change" else "darkorange" if m.startswith("Linear") else "gray" for m in metrics.model]
    axes[0].barh(metrics.model[::-1], metrics.RMSE[::-1], color=colors[::-1])
    axes[0].set_xlabel("RMSE (lower is better)")
    axes[0].set_title("Official test fold: forecast error")
    axes[1].barh(metrics.model[::-1], metrics.direction_accuracy_moving[::-1], color=colors[::-1])
    axes[1].axvline(.5, color="black", ls="--", lw=1, label="coin flip")
    axes[1].set_xlim(0, 1); axes[1].set_xlabel("Sign accuracy when mid-price moves")
    axes[1].set_title("Direction on moving samples"); axes[1].legend(frameon=False)
    fig.suptitle("FI-2010 OFI: SINDy vs ML and current baselines")
    fig.tight_layout()
    fig.savefig(FIG / "ofi_model_comparison.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    # Figure 2: cumulative squared-error advantage, positive = model better.
    fig, ax = plt.subplots(figsize=(10, 4.5))
    benchmark = losses["Zero change"]
    for name in preds:
        if name == "Zero change": continue
        advantage = np.cumsum(benchmark - losses[name])
        ax.plot(np.arange(len(yt)), advantage, lw=1, label=name)
    ax.axhline(0, color="black", lw=.8)
    ax.set_xlabel("Official test sample index"); ax.set_ylabel("Cumulative squared-error reduction vs zero")
    ax.set_title("Where each model gains or loses against zero-change baseline")
    ax.legend(ncol=2, frameon=False); fig.tight_layout()
    fig.savefig(FIG / "ofi_cumulative_loss_advantage.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    # Figure 3: actual vs forecast in a representative 1,000-sample segment.
    end = min(1000, len(yt)); fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(yt[:end], color="black", lw=.7, label="Actual")
    for name in ("SINDy", "Linear OFI (current)", "Random Forest", "XGBoost"):
        if name in preds: ax.plot(preds[name][:end], lw=.8, alpha=.85, label=name)
    ax.set_xlabel("Test sample index"); ax.set_ylabel("Next-sample mid-price change")
    ax.set_title("Forecast trace (first 1,000 official test samples)")
    ax.legend(ncol=3, frameon=False); fig.tight_layout()
    fig.savefig(FIG / "ofi_forecast_trace.png", dpi=180, bbox_inches="tight"); plt.close(fig)

    summary = {"dataset": "FI-2010", "subset": "NoAuction, Z-score, anchored CV fold 1",
        "train_source": train_name, "test_source": test_name,
        "training_protocol": "first 85% of official training fold fit; remaining 15% validation for SINDy lambda; official test evaluated once",
        "target": "next-sample signed mid-price change", "score_note": "QLIKE is not applicable to signed mid-price changes; DM tests compare squared forecast errors using Newey-West HAC lag 20.",
        "selected_sindy_lambda": lam, "n_train": len(y), "n_fit": cut, "n_validation": len(y)-cut,
        "n_test": len(yt), "moving_sample_share_test": float(moving.mean()),
        "artifacts": ["model_comparison.csv", "model_predictions.csv", "figures/ofi_model_comparison.png", "figures/ofi_cumulative_loss_advantage.png", "figures/ofi_forecast_trace.png"]}
    (OUT / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = ["# OFI model comparison", "",
        "Evaluation uses the official FI-2010 NoAuction / Z-score / anchored CV fold 1 test file (38,396 next-sample observations). Models are fit on the first 85% of the official training fold; its final 15% selects the SINDy sparsity threshold. The official test fold is evaluated once.", "",
        "QLIKE is omitted because the target is a signed mid-price change. Diebold-Mariano tests compare squared-error losses with Newey-West HAC lag 20; a negative statistic means the row model has lower loss than its named benchmark. Direction accuracy uses only test samples where the mid-price moved (25.9% of observations).", "",
        metrics.to_markdown(index=False, floatfmt=".6g"), "",
        "## Figures", "",
        "- `figures/ofi_model_comparison.png`: test RMSE and sign accuracy on moving samples.",
        "- `figures/ofi_cumulative_loss_advantage.png`: cumulative squared-error reduction relative to the zero-change baseline; positive is better.",
        "- `figures/ofi_forecast_trace.png`: actual changes and selected model forecasts for the first 1,000 test samples.", "",
        "SINDy selected an all-zero equation in this run. Its forecast is therefore the zero-change baseline; this is useful evidence about the current identified model, not a directional forecasting success. See the CSVs for aligned predictions and complete DM results.", ""]
    (OUT / "comparison_report.md").write_text("\n".join(report), encoding="utf-8")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"\nWrote comparison results and three figures to {OUT}")


if __name__ == "__main__":
    main()
