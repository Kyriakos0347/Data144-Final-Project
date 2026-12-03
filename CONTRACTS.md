# CONTRACTS: the interface between every stage

Read this before you touch the repo. **Do not change anything in this file or in the constants
of `src/features.py` without the whole team agreeing.** If something here is impossible, stop
and write the problem in your `handoff/` note instead of working around it.

## Global rules
- The repo is the only handoff channel. A stage is done when its outputs are pushed to `main`.
- Only write to paths you own (table below). You can read anything. Run `git pull --rebase` before every push.
- Import constants from `src/features.py`; never retype them: `ALL_FEATURES`, `NUMERIC`, `CATEGORICAL`,
  `ID_COLS`, `TARGET`, `SEED` (=144), `TRAIN_END` (2026-08-01), `VALID_START` (2026-07-01), `RAW_COLS`.
- Split: train = `game_date < TRAIN_END`; test = `game_date >= TRAIN_END`. Tuning only on
  train (fit on `< VALID_START`, validate on `[VALID_START, TRAIN_END)`). **Never tune on test.**
- Keep every data file < 95MB (GitHub's hard limit is 100MB). Save as Parquet with `compression="zstd"`, `index=False`.
- Figures: PNG, 200 dpi, 16:9-friendly (e.g. `figsize=(10, 5.6)`), readable titles and axis labels with
  units, saved as `figures/<stage>_<name>.png`.
- Every stage writes `handoff/<stage>.md` with what was done, decisions made, key numbers,
  a list of output files and known problems. The slides stage builds from these notes.
- Season fallback: if 2026 data can't be pulled, stage 1 switches to 2025 and the whole team
  updates `TRAIN_END`/`VALID_START` years in `src/features.py` in one commit.

## Ownership & I/O

| # | Stage | Owner writes | Reads |
|---|---|---|---|
| 1 | Data pull | `data/raw/statcast_2026_MM.parquet`, `notebooks/01_pull.ipynb`, `handoff/01_pull.md` | — |
| 2 | Features | `data/model_table.parquet`, `src/features.py` (bug fixes only, not constants), `notebooks/03_features.ipynb`, `handoff/03_features.md` | §1 |
| 3 | EDA | `figures/eda_*.png`, `notebooks/02_eda.ipynb`, `handoff/02_eda.md` | §1, §2 |
| 4 | Modeling | `models/*.joblib`, `results/metrics.csv`, `results/ablation.csv`, `results/test_predictions.parquet`, `results/versions.json`, `figures/model_*.png`, `notebooks/04_models.ipynb`, `handoff/04_models.md` | §2 |
| 5 | Interpretation & case studies | `results/importance.csv`, `figures/interp_*.png`, `figures/case_*.png`, `notebooks/05_case_studies.ipynb`, `handoff/05_case_studies.md` | §2, §4 |
| 6 | Slides | slide deck (Slides artifact → PDF), `handoff/06_slides.md` | all `handoff/`, `figures/`, `results/` |

## §1 Raw data
- Files: `data/raw/statcast_2026_MM.parquet`, one per month (MM = 03…09). Load all with `src.features.load_raw()`.
- Rows: regular season only (`game_type == "R"`), every pitch (not just swings).
- Columns: exactly `RAW_COLS`, Statcast's original names and dtypes.

## §2 Model table
- File: `data/model_table.parquet`, built only by `build_model_table(load_raw())`.
- One row per swing (bunts excluded). Columns, in order: `ID_COLS + [TARGET] + ALL_FEATURES`.
- `whiff` int {0,1}. `game_date` datetime64. No NaN in any `ALL_FEATURES` column.
  `pitch_type` string; everything else in `ALL_FEATURES` numeric.

## §4 Modeling outputs
- `models/best_model.joblib`: a fitted sklearn `Pipeline` (preprocessing included) such that
  `model.predict_proba(df[ALL_FEATURES])[:, 1]` returns P(whiff) for any DataFrame with those columns.
  Refit on the full train split. Also save each model as `models/<model_name>.joblib` if < 95MB.
- `model_name` values: `logreg`, `adaboost`, `mlp`, `hgb` (optional).
- `results/metrics.csv` columns: `model, feature_set, roc_auc, pr_auc, log_loss, n_train, n_test, fit_seconds`
  (test-set scores, `feature_set = "all"`).
- `results/ablation.csv`: same columns, best model only, `feature_set` ∈ {`stuff`, `location`, `stuff+location`, `all`}
  built from `FEATURE_GROUPS` keys: `stuff` = stuff, `location` = location,
  `stuff+location` = both, `all` = every group (context + pitch_type only appear in `all`).
- `results/test_predictions.parquet`: test rows with `game_pk, at_bat_number, pitch_number, pitcher, batter, whiff`
  plus one column `p_<model_name>` per model.
- `results/versions.json`: `{"python": ..., "sklearn": ..., "pandas": ..., "numpy": ...}`. Stage 5 must
  install the same scikit-learn version before loading the joblib.

## §5 Interpretation outputs
- `results/importance.csv` columns: `feature, importance_mean, importance_std, method`. `method` is `drop_column`
  (retrain without one feature) or `drop_group` (retrain without a whole `FEATURE_GROUPS` group); `importance_std` is empty.
- `results/threshold_metrics.csv`: accuracy, precision and recall for each model at threshold 0.5 (from notebook 04).
- Case-study heatmaps: predicted P(whiff) over a plate grid (`plate_x_n` −1.5…1.5 ft, `plate_z_norm` −0.5…1.5),
  catcher's view, strike zone drawn, one pitcher and one batter.
- **Grid rows must be built with `src.features.location_grid()`**, which recomputes `in_zone` and
  `dist_from_zone` for each grid point. Changing only `plate_x_n`/`plate_z_norm` gives wrong heatmaps
  (the model leans on the derived zone features: the same pitch scores 0.54 vs 0.90 depending on them).
- `plate_x_n` is in the pitcher's mirrored frame (glove side = +x for both hands). For a left-handed pitcher,
  either label the axis "arm side ← → glove side" or multiply x by −1 to show the true catcher's view.
