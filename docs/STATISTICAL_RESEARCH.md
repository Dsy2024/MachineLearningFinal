# Phase 3 isolated statistical research

Use the existing `.venv`. Additional, pinned CPU dependencies are in
`requirements/statistical.txt`. Install with `uv pip install --python .venv/bin/python -r requirements/statistical.txt`.

Run stages in order:

```sh
.venv/bin/python -m src.statistical_research --stage A
.venv/bin/python -m src.statistical_research --stage B
.venv/bin/python -m src.statistical_research --stage C
.venv/bin/python -m src.statistical_research --stage D
.venv/bin/python -m src.statistical_research --stage E
.venv/bin/python -m src.statistical_research --stage F
.venv/bin/python -m src.statistical_research --stage G
```

Default configuration: `configs/statistical_research.json`. For a new experiment,
copy the configuration and change `experiment_id`, `reports`, and `artifacts`.
Completed inner/outer fits are checkpointed under the isolated artifact directory;
rerunning the same stage reuses matching code/config/snapshot checkpoints.
Changed source hashes create new checkpoints, preserving previous results.
`runtime_events.jsonl` retains all runs and their actual runtime/source archives.
The numeric feature cache uses a read-only float32 NumPy memmap; targets remain
float64. Fitting dtype depends on the estimator and preprocessing (e.g. one-hot stacking
upcasts Ridge to float64, while market Ridge/OLS can remain float32). Score
arithmetic and original targets are float64. The original manifest description
is corrected by `precision_manifest_correction.json` without modifying its
archived bytes; see `model_numeric_dtypes.csv`. Precision sensitivity has not been
separately benchmarked.
Four BLAS/OpenMP threads and one model at a time bound CPU use; MI uses four jobs
without concurrent model fits. No nested cross-validation worker pools.

`ML_RESEARCH_REPORTS`, `ML_RESEARCH_ARTIFACTS`, `ML_PROJECT_DATA_ROOT` can override
paths; all research sources and model logic resolve relative paths against the
repository. The frozen source cache and reference OOFs are explicit dependencies,
not automatically regenerated with future downloads. Copy them privately to the
same relative paths on Linux or create a new config pointing to their locations.
`data_root` identifies the manual ingestion directory for interoperability;
Phase 3 deliberately does not scan it or silently change the frozen study data.
The normal production command stays `python -m src.cli run-daily --date YYYY-MM-DD`.

Models, submissions, the model pointer and their metadata are hashed and verified
before/after stages. This module does not change the production registry, submit,
or promote a candidate. Research shadows are saved under the research reports.
Dates already exposed in prior research are development diagnostics, not a fresh
independent final test. Historical availability and corporate-action vintages
remain unverified before the real snapshot archive began.

For future early/post-US/08:30 comparisons, keep downloading manually and run the
existing daily command at each **actual** acquisition before 09:00. Its immutable
snapshot directory retains every invocation. `actual_snapshot_inventory.csv` only
lists actual saved inputs. Re-running Phase 3 G inventories them; missing pairs
remain missing. The prospective protocol is frozen in `prospective_protocol.json`.
Do not interpret repeated runs of the same file as a new source version.

The separate command below refreshes research-only shadow checks against the most
recent genuinely archived preopen input for the configured shadow date. It does
not fetch or manufacture a later source version, and never writes a submission:

```sh
.venv/bin/python -m src.statistical_research.shadow
```

## GitHub / H200 migration

`.gitignore` now excludes local datasets, ZIPs, artifacts, SQLite stores, private
submissions and credentials. **It cannot untrack files already in Git or erase
history.** `git_safety_audit.json` inventories tracked sensitive/bulk paths and
sizes. No push, history rewrite, remote mutation, data deletion, or untracking is
performed. Use a new clean repository/branch export containing only reviewed
source/config/tests/docs plus the lock file; keep original repository untouched.
Before publishing, inspect `git ls-files`, all commit history, license/competition
rules, and reports for data extracts or machine paths. Transfer licensed data and
models privately, verify SHA-256 manifests on both machines, keep credentials in
environment variables. Do not push the current repository wholesale.

On Linux recreate Python 3.13 CPU environment first and reproduce baseline hashes
or documented floating point tolerances. Then create a new experiment config
with `xgb_device: cuda`; GPU algorithms need not reproduce CPU bit-for-bit.
Record OS, Python, CUDA, driver, GPU model, library/lock and source hashes. Begin
with the same small XGBoost configurations; do not change validation or use outer
scores to allocate new search trials. A PyTorch stock/time model is future work,
not implemented or run here. H200 has not been benchmarked by this study.

Create a source-only transfer archive (no Git history, datasets, models or reports):

```sh
.venv/bin/python scripts/export_research_source.py --output artifacts/migration/source.zip
```

The exporter refuses overwrites and records per-file SHA-256. This is a starting
point for publication review, not a guarantee that all source/config text is
publishable; inspect it for embedded secrets and license/competition restrictions.

The original ElasticNet alpha-max diagnostic can be reconstructed, read-only,
with `.venv/bin/python scripts/phase3_current_regularization.py`; it requires the
original private model source archive and exact training cache. It does not fit
or replace a model. Shadow fit manifests reject source/config changes under an
existing snapshot: use a new experiment directory for changed candidate recipes.

For a fresh Linux **CPU** environment, `requirements/research-environment.txt`
pins the actual resolved package versions of this run (no private package URLs).
Create a Python 3.13 venv and install that file with `uv pip`; this avoids relying
on installing the repository itself as a distribution. Original production lock
files remain unchanged. Platform wheels and floating point behavior still need
verification after migration.

The project manifest requests `xgboost-cpu`; the actual installed Mac distribution
is named `xgboost` 3.4.1 and its inspected `build_info()` has `USE_CUDA=false`
(see `hardware_capabilities.json`). Setting `device=cuda` alone cannot enable GPU
algorithms in this binary. The resolved environment file retains actual distribution
names; a Linux wheel can have different compiled capabilities even at the same version. In a separate GPU environment remove the CPU-only package and
install the matching GPU-capable `xgboost`/CUDA variant for the server driver,
then save a separate environment lock. See the
[official installation guide](https://xgboost.readthedocs.io/en/stable/install.html).

Two exploratory shadows (Ridge statistical and GAM), proposed after the historical
comparison, are saved separately with:

```sh
.venv/bin/python -m src.statistical_research.shadow --cohort exploratory
```

They do not inherit the primary cohort's preregistration claim. A separate dated
protocol records their post-hoc discovery and requires future multiplicity
correction across all seven candidates. These commands are frozen historical
study/shadow checks; collecting and evaluating genuinely new trading dates still
requires actual later official inputs and published labels. No absent future
snapshots, future outcomes, or automated deployment are claimed.

Replay the **already fitted** seven native shadows without refitting or changing
any original shadow artifact:

```sh
.venv/bin/python -m src.statistical_research.replay
```

It verifies input/model hashes, repeats each native prediction bit-for-bit, checks
CSV values at 1e-12 and direction/order exactly, then saves only a separate replay
receipt. This read-only path is useful after equivalent performance refactors;
the training shadow command intentionally rejects changed fit source manifests.
