# SINDy

This repository contains two related market-modeling projects:

- [`vol/`](vol/README.md) — daily S&P 500 volatility dynamics and forecasts, including the walk-forward comparisons with GARCH, machine-learning, and other baselines.
- [`OFI/`](OFI/README.md) — FI-2010 order-flow imbalance and next-sample mid-price comparisons.

The shared pinned Python dependencies are in [`requirements.txt`](requirements.txt). The local virtual environment is `.venv/` at the repository root.

Run the OFI comparison from the repository root with:

```powershell
.venv\Scripts\python.exe OFI\compare_ofi.py
```

For volatility, follow the setup and pipeline instructions in [`vol/README.md`](vol/README.md); run its scripts with `vol` as the working directory.
