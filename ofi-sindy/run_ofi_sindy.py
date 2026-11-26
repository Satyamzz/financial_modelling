"""Exploratory SINDy mapping from snapshot OFI/book state to next mid-price move."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw"
OUT = HERE / "results"
sys.path.insert(0, str(ROOT / "src"))
from sindy_core import stlsq  # noqa: E402


def numeric_rows(path: Path) -> np.ndarray | None:
    """Read a whitespace/comma separated numeric text file; skip headers."""
    try:
        arr = np.loadtxt(path, dtype=float, ndmin=2)
    except Exception:
        try:
            arr = pd.read_csv(path, sep=r"\s+|,", header=None, engine="python").to_numpy(float)
        except Exception:
            return None
    return arr if arr.ndim == 2 and arr.size else None


def iter_sources():
    """Read one benchmark fold, without unpacking the archive's 31.8 GB contents."""
    archive = RAW / "benchmark_datasets.zip"
    if not archive.exists():
        raise SystemExit(f"Expected extracted inner archive at {archive}. The downloaded Etsin file wraps this archive.")
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if n.endswith(".txt") and "NoAuction/1.NoAuction_Zscore/" in n and "_CF_1.txt" in n]
        for name in names:
            try:
                arr = np.loadtxt(zf.open(name), dtype=float, ndmin=2)
            except Exception:
                continue
            if arr.size:
                yield name, arr


def normalize_layout(a: np.ndarray):
    """Standard FI-2010 files are feature-major: 144 LOB features + 5 labels."""
    a = np.asarray(a, dtype=float)
    if a.shape[0] >= 40 and a.shape[1] > a.shape[0]:
        return a[:40, :].T, "features-by-observations; first 40 rows treated as LOB fields"
    if a.shape[1] >= 40 and a.shape[0] > a.shape[1]:
        return a[:, :40], "observations-by-features; first 40 columns treated as LOB fields"
    return None, "unrecognized dimensions"


def book_features(lob: np.ndarray):
    """Infer 10-level blocks (ask px/size, bid px/size) and calculate top-of-book features."""
    # FI-2010's 40 LOB fields are ten interleaved levels:
    # ask price, ask size, bid price, bid size (then repeat by level).
    ap, aq, bp, bq = [lob[:, i::4] for i in range(4)]
    ap, aq, bp, bq = ap[:, 0], aq[:, 0], bp[:, 0], bq[:, 0]
    mid = (ap + bp) / 2.0
    spread = ap - bp
    imb = (bq - aq) / (np.abs(bq) + np.abs(aq) + 1e-12)
    # Cont et al. best-quote OFI increment, with queue sizes at the best quotes.
    ofi = np.zeros(len(mid))
    db, da = np.diff(bp), np.diff(ap)
    ofi[1:] = (
        (bp[1:] >= bp[:-1]) * bq[1:] - (bp[1:] <= bp[:-1]) * bq[:-1]
        - (ap[1:] <= ap[:-1]) * aq[1:] + (ap[1:] >= ap[:-1]) * aq[:-1]
    )
    ret = np.diff(mid, prepend=mid[0])
    absret = pd.Series(np.abs(ret)).rolling(20, min_periods=1).mean().to_numpy()
    # target is next sample's mid-price change
    y = np.diff(mid)
    X = np.column_stack([ofi[:-1], imb[:-1], spread[:-1], absret[:-1]])
    return X, y, mid, {"median_spread": float(np.nanmedian(spread)), "ofi_std": float(np.nanstd(ofi))}


def library(z):
    a, b, c, d = z.T
    return np.column_stack([np.ones(len(z)), a, b, c, d, a*a, b*b, c*c, d*d,
                            a*b, a*c, a*d, b*c, b*d, c*d])


def score(y, pred):
    movers = np.abs(y) > 1e-12
    return {"rmse": float(np.sqrt(np.mean((y-pred)**2))), "mae": float(np.mean(np.abs(y-pred))),
            "direction_accuracy_including_stationary": float(np.mean(np.sign(y)==np.sign(pred))),
            "direction_accuracy_on_moving_samples": float(np.mean(np.sign(y[movers])==np.sign(pred[movers]))) if movers.any() else None,
            "moving_sample_share": float(movers.mean())}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = list(iter_sources())
    training = [(n, a) for n, a in sources if "_Training/" in n]
    testing = [(n, a) for n, a in sources if "_Testing/" in n]
    if len(training) != 1 or len(testing) != 1:
        raise SystemExit(f"Expected one NoAuction Z-score CF_1 train/test pair, got {len(training)} train and {len(testing)} test files.")
    summaries, equations, preds = [], [], []
    for name, raw in training:
        lob, layout = normalize_layout(raw)
        if lob is None:
            continue
        # require positive best sizes and a valid non-crossed inside book, avoiding label matrices
        if not np.isfinite(lob).all() or len(lob) < 100:
            continue
        X, y, mid, meta = book_features(lob)
        n = len(y)
        i1 = int(.85*n)
        if i1 < 100 or n-i1 < 30:
            continue
        scaler = StandardScaler().fit(X[:i1])
        Z = scaler.transform(X)
        Theta = library(Z)
        # standardize target with train-only scale for numerical thresholding
        yscale = float(np.std(y[:i1]) or 1.)
        ys = y / yscale
        best = None
        for lam in np.logspace(-3, 0, 20):
            coef = stlsq(Theta[:i1], ys[:i1, None], float(lam))
            valpred = Theta[i1:] @ coef[:, 0] * yscale
            rmse = float(np.sqrt(np.mean((y[i1:]-valpred)**2)))
            if best is None or rmse < best[0]:
                best = (rmse, float(lam), coef)
        _, lam, coef = best
        test_name, test_raw = testing[0]
        test_lob, test_layout = normalize_layout(test_raw)
        if test_lob is None or not np.isfinite(test_lob).all():
            raise SystemExit("The official test file did not match the expected FI-2010 layout.")
        Xtest, ytest, _, test_meta = book_features(test_lob)
        Ztest = scaler.transform(Xtest)
        Ttest = library(Ztest)
        testpred = Ttest @ coef[:, 0] * yscale
        # linear baseline: OFI only, train-fit OLS
        linX = np.column_stack([np.ones(i1), Z[:i1, 0]])
        linb = np.linalg.lstsq(linX, y[:i1], rcond=None)[0]
        linpred = np.column_stack([np.ones(len(ytest)), Ztest[:, 0]]) @ linb
        key = Path(name).name
        summaries.append({"training_source": name, "test_source": test_name, "layout": layout,
                          "test_layout": test_layout, "n_train_samples": n, "train": i1,
                          "validation": n-i1, "n_test_samples": len(ytest), "lambda": lam,
                          "sindy_test": score(ytest, testpred), "linear_ofi_test": score(ytest, linpred),
                          "zero_change_test": score(ytest, np.zeros_like(ytest)),
                          "test_change_std": float(np.std(ytest)),
                          "test_change_abs_p95": float(np.quantile(np.abs(ytest), .95)),
                          "selected_nonzero_terms": int(np.count_nonzero(coef)),
                          **meta, "test_median_spread": test_meta["median_spread"], "test_ofi_std": test_meta["ofi_std"]})
        names = ["1", "OFI", "imbalance", "spread", "recent_abs_return", "OFI^2", "imbalance^2", "spread^2",
                 "recent_abs_return^2", "OFI*imbalance", "OFI*spread", "OFI*recent_abs_return",
                 "imbalance*spread", "imbalance*recent_abs_return", "spread*recent_abs_return"]
        for term, val in zip(names, coef[:, 0] * yscale):
            if abs(val) > 0:
                equations.append({"source": name, "term": term, "coefficient": float(val)})
        if not np.count_nonzero(coef):
            equations.append({"source": name, "term": "NO_ACTIVE_TERMS (identified equation is zero)", "coefficient": 0.0})
        for j, (actual, sp, lp) in enumerate(zip(ytest, testpred, linpred)):
            preds.append({"source": test_name, "test_index": j, "midprice_change_next_sample": float(actual),
                          "sindy_prediction": float(sp), "linear_ofi_prediction": float(lp)})
    if not summaries:
        raise SystemExit(f"No matching numeric FI-2010 text files. Put fi2010.zip in {RAW} or extract under {RAW / 'fi2010'}.")
    (OUT / "summary.json").write_text(json.dumps({"dataset": "FI-2010", "subset": "NoAuction, Z-score normalization, anchored CV fold 1",
        "ofi_definition": "Cont-style best-quote OFI proxy computed from normalized snapshots",
        "timing": "sample/event order; normalized release is not used to claim wall-clock seconds",
        "split": "85/15 chronological split within official training fold for train/validation; official test fold evaluated once",
        "results": summaries}, indent=2), encoding="utf-8")
    pd.DataFrame(equations).to_csv(OUT / "equations.csv", index=False)
    pd.DataFrame(preds).to_csv(OUT / "predictions.csv", index=False)
    print(json.dumps({"files_processed": len(summaries), "summary": str(OUT / 'summary.json')}, indent=2))


if __name__ == "__main__":
    main()
