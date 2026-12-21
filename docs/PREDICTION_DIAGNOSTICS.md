# Saved daily prediction diagnostics

Run after a prediction has saved its CSV, metadata, model and input snapshot:

```bash
.venv/bin/python scripts/check_daily_signals.py --date YYYY-MM-DD
```

This reads the model pinned by that submission's metadata and verifies its SHA-256. It does not train, ingest new files, move `current.json`, use the target day's label, regenerate features from later data, or rewrite submissions. An all-down/all-up result is a notice; hash, column, conversion and CSV mismatches are failures (exit status 2). For classification the decision threshold is 0.5, so a positive probability below 0.5 is correctly down; the script checks positive **decision margin**, not merely positive raw values. Regression uses return > 0.

For matching historical OOS direction frequencies, explicitly select the report for the same pipeline and family:

```bash
.venv/bin/python scripts/check_daily_signals.py --date 2026-11-17 \
  --history reports/freshness_study/C/backtest/oof_predictions.csv
```

`--metadata PATH` selects a particular archived forecast. `--output NEW_DIRECTORY` selects a new directory; overwriting an existing diagnostics directory is refused. Default outputs are under `reports/diagnostics/<date>/check_<timestamp>/`.

Outputs:

- `per_stock_debug.csv`: raw output, threshold/margin, saved and independently expected direction, probability for classifiers, NaN/inf flags, model name/type and main input values/z-scores/source dates.
- `feature_drift.csv`: current min/max/mean, original fitted scaler mean/std, max absolute z-score, missingness and training-bin PSI. Where available, archived diagnostic training min/max are explicitly identified as prior audit statistics.
- `feature_values.csv`: every stock/feature value, fitted z-score, approximate training percentile **interval**, imputation flag and saved source/freshness evidence.
- `linear_contributions.csv` and `per_stock_contributions.csv`: for a selected linear regressor, exact intercept/feature decomposition checked against native predictions.
- `historical_daily_distribution.csv` and `historical_uniform_dates.csv`: every prior OOS date's raw min/max/mean/std and up count; near-uniform is defined as <=2 or >=48 up among 50.
- `summary.json`: checks, hashes, selected model, timestamp/source and reference-data limitations.

Single-day Top50 inputs are compared with the model's original rolling Top100 training reference. Composition, small daily sample sizes and global features shared by all stocks matter: a large PSI for one shared global value repeated 50 times is not an independent statistical drift test. Freshness metadata must be interpreted separately from economic values. Exact recent-60-day statistics are not computed by this quick audit; they require the original training feature cache. It never creates a substitute reference from later downloads.

For derived features, `source_date` denotes the latest known direct input date. Individual dependency dates remain in `source_dependencies`. Cross-sectional full Top100 lineage cannot be recovered from a saved Top50 matrix alone; unavailable lineage remains explicitly missing, rather than fabricated. Such missing provenance cells are distinct from NaN model inputs.

On relocation, the script resolves repository-local files or hash-matching original_evidence backups. It uses the model pinned by the saved metadata, not a different current model. The saved final model and input features are sufficient for this audit and shared prediction; complete historical data reconstruction is outside this tool’s scope. No deployment pointer is changed.

The independently rechecked 2026-11-17 result, including raw-source crosschecks, is in `reports/diagnostics/2026-11-17/recheck_final/REPORT.md`.

For the simpler team goal of executing the same final model on the same inputs, use scripts/predict_shared.py and docs/TEAM_ARTIFACTS.md. This does not require restoring version_store.
