# Stage 4: Modeling handoff

> **Update (Dec 2):** calibration curves and the Brier score were removed because they weren't covered in class. `model_calibration.png` is replaced by `model_confusion.png` (confusion matrix for gradient boosting at threshold 0.5), and accuracy/precision/recall for all four models are in `results/threshold_metrics.csv`. Mentions of Brier and calibration below are out of date.


## What was done
- Trained four classifiers for P(whiff | swing) on `data/model_table.parquet`: logistic regression,
  AdaBoost, MLP, and HistGradientBoosting. Each is one sklearn `Pipeline` made of a `ColumnTransformer`
  (StandardScaler on `NUMERIC`, `OneHotEncoder(handle_unknown="ignore")` on `CATEGORICAL`) followed by the
  classifier. All constants and feature lists are imported from `src/features.py`.
- Split (from `src/features.py`): tuning fits on `game_date < VALID_START` (Mar 25–Jun 30, 176,331 swings) and
  validates on `[VALID_START, TRAIN_END)` (July, 52,250). The chosen settings were then refit on the
  full train split (< Aug 1, 228,581). The test set (Aug–Sep, 108,557) was scored once, at the end.
  The notebook locks the family and its settings on July and writes them to `results/validation_selection.json` before refitting.
- Selection rule: highest validation PR-AUC, with log loss as the tiebreak. PR-AUC is the headline
  metric because whiffs are the minority class (test base rate 0.228).
- Feature-group ablation for the best model, scored on test.
- Code: `notebooks/04_models.ipynb` (executed, with outputs, including the full tuning table).

## Hyperparameters chosen, and why
| model | grid tried (validation) | chosen | why |
|---|---|---|---|
| logreg | C ∈ {0.01, 0.1, 1, 10} | C = 0.01 | All four scored within 0.0001 PR-AUC of each other, so regularization doesn't matter with 228k rows and about 30 features. 0.01 was nominally best. |
| adaboost | (depth, n_est, lr) ∈ {(1,200,1.0), (2,200,0.5), (3,200,0.5), (3,200,1.0)}, tuned on a 100k sample | depth-3 trees, 200 estimators, lr 0.5 | Stumps were clearly worst (PR-AUC 0.550). Depth 3 captures zone × pitch interactions (0.571). lr 0.5 beat 1.0 on PR-AUC and log loss. |
| mlp | hidden ∈ {(64,32), (128,64)} × alpha ∈ {1e-4, 1e-3}; early_stopping, batch 512; tuned on a 100k sample | (64, 32), alpha 1e-4 | The smaller net was slightly better (0.588 vs 0.586), so the larger one doesn't help. Alpha made almost no difference. The full-train refit early-stopped after 15 epochs. |
| hgb | lr ∈ {0.05, 0.1} × max_leaf_nodes ∈ {31, 63}; max_iter 500 with early stopping, l2 = 1.0 | lr 0.05, 63 leaves | Best on both validation PR-AUC (0.592) and log loss. All four configs were within 0.0015. The refit stopped at 337 trees. |

AdaBoost and MLP were tuned on a 100k random sample (`SEED = 144`) of the Mar–Jun rows to keep the grid quick,
then refit on the full train split. Logreg and HGB were tuned on all Mar–Jun rows.

## Results (test set, Aug–Sep 2026, n = 108,557; `results/metrics.csv`)
| model | ROC-AUC | PR-AUC | log loss | Brier | fit (s) |
|---|---|---|---|---|---|
| logreg | 0.742 | 0.547 | 0.453 | 0.1430 | 0.9 |
| adaboost | 0.770 | 0.572 | 0.498 | 0.1584 | 217.8 |
| mlp | 0.783 | 0.590 | 0.430 | 0.1356 | 6.2 |
| hgb | 0.788 | 0.595 | 0.426 | 0.1345 | 10.9 |

A model that always predicts the base rate gets PR-AUC 0.228, Brier ≈ 0.176 and log loss ≈ 0.536.

Best model: `hgb` (HistGradientBoosting). It led July average precision (0.5922, followed by the MLP at 0.5885). The saved HGB pipeline also led all four reported test metrics.
The MLP is a close second (−0.005 PR-AUC). Both nonlinear models clearly beat the linear baseline (+0.05 PR-AUC, +0.05 ROC-AUC),
which fits the EDA: whiff rate depends on location in a non-monotone way (zone edges, chase pitches) and on pitch type × location interactions.

## Ablation (`results/ablation.csv`, HGB with the same hyperparameters)
| feature set | ROC-AUC | PR-AUC | log loss |
|---|---|---|---|
| stuff | 0.646 | 0.340 | 0.513 |
| location | 0.745 | 0.546 | 0.453 |
| stuff+location | 0.771 | 0.567 | 0.440 |
| all | 0.788 | 0.595 | 0.426 |

Location matters much more than stuff. Location alone (4 features) reaches PR-AUC 0.546, about as good as the full logistic regression,
while stuff alone (11 features) reaches only 0.340. Stuff still adds on top of location (+0.021), and count, handedness and pitch type add another +0.028.

## Output files
- `results/metrics.csv`, `results/ablation.csv`: columns and `feature_set` values exactly as CONTRACTS §4
- `results/test_predictions.parquet`: 108,557 test rows with `game_pk, at_bat_number, pitch_number, pitcher, batter, whiff, p_logreg, p_adaboost, p_mlp, p_hgb`
- `results/versions.json`: python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3. Stage 5: install sklearn 1.9.1 before loading.
- `models/logreg.joblib` (2 KB), `models/adaboost.joblib` (0.1 MB), `models/mlp.joblib` (0.1 MB), `models/hgb.joblib` and `models/best_model.joblib` (1.2 MB). All are far under 95 MB, so every model is committed.
- `figures/model_roc_pr.png`, `figures/model_calibration.png`, `figures/model_ablation.png`
- `notebooks/04_models.ipynb`, `handoff/04_models.md`

Verified: `best_model.joblib` reloads in a fresh process, `predict_proba(df[ALL_FEATURES])[:, 1]` runs on the test rows,
and the output matches `p_hgb` in `test_predictions.parquet`.

## Caveats
- AdaBoost probabilities are badly calibrated. Its scores are squeezed into roughly 0.2–0.7 (see `model_calibration.png`),
  which is why its log loss and Brier are worse than logreg's even though it ranks swings better. Use it for ranking only,
  or add calibration if someone needs it. HGB, MLP and logreg are all close to the diagonal.
- Tuning gains were small. Within each model family the configs differed by ≤ 0.003 validation PR-AUC (≤ 0.02 for AdaBoost).
  The differences between model families matter much more than the hyperparameters.
- HGB and MLP early stopping use a *random* 10% of the training rows as their internal validation set, not a date-based one.
  This only decides when to stop adding trees or epochs. The July validation and the test set stay date-based.
- `spin_axis` is used raw (it's circular). Trees handle that fine, but it slightly handicaps logreg and the MLP. No sin/cos was added
  because that would change the shared feature list.
- Rare pitch types were not grouped. EP and FA appear only in the test months, so `handle_unknown="ignore"` encodes them as all-zero
  (2 + 7 swings, negligible).
- Inherited from Stage 2: fastball baselines (`*_diff_fb`) use the full season, including test months (no outcome leakage), and
  the model sees each pitch on its own (no sequencing, no batter identity).
- One season only, with an Aug–Sep test window. The whiff rate barely shifts (train 0.231, test 0.228), but September call-ups and
  roster changes mean these numbers may not carry over to another season unchanged.

## Stage 5 can start
Load `models/best_model.joblib` (sklearn 1.9.1) and call `predict_proba(df[ALL_FEATURES])[:, 1]`. For importance, run
permutation importance on the test split with the HGB pipeline. Per-model test predictions are in `results/test_predictions.parquet`.
