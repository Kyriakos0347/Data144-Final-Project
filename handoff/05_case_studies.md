# Stage 5: Interpretation & case studies (handoff)

> **Update (Dec 2):** permutation importance and the partial-dependence plots were removed because they weren't covered in class. Importance is now drop-column importance: gradient boosting is retrained without each feature (and without each feature group) and the drop in test PR-AUC is recorded in `results/importance.csv` and `interp_importance*.png`. The `interp_pdp_*.png` figures no longer exist. Permutation and PDP numbers below are out of date; the case-study heatmaps are unchanged.


## What was done
- Installed scikit-learn 1.9.1 (from `results/versions.json`; pandas 3.0.5 and numpy 2.5.3 also match) and loaded `models/best_model.joblib`
  (the HGB pipeline). Checked that it reproduces `p_hgb` in `results/test_predictions.parquet` exactly.
- Part A: permutation importance per feature and grouped by `FEATURE_GROUPS`, plus partial-dependence plots.
- Part B: location heatmaps for Paul Skenes (top 3 pitch types), and an actual-vs-predicted whiff map for Shohei Ohtani.
- Every heatmap grid is built with `src.features.location_grid()`, so `in_zone` and `dist_from_zone` are recomputed at each grid point (CONTRACTS §5).
- Code: `notebooks/05_case_studies.ipynb` (executed, with outputs). Seed = `SEED` (144) everywhere.

## Part A: what drives whiffs

### Permutation importance (`results/importance.csv`, `figures/interp_importance.png`)
These are scored on a 50,000-swing random sample of the Aug–Sep test set. Scoring = average precision (PR-AUC); baseline on the sample is 0.597.
There are 5 shuffles per feature. Importance = the drop in PR-AUC when that feature is shuffled.

| rank | feature | plain English | PR-AUC drop |
|---|---|---|---|
| 1 | `dist_from_zone` | Distance outside the strike zone | 0.212 |
| 2 | `plate_z_norm` | Height in the batter's strike zone | 0.091 |
| 3 | `strikes` | Strikes in the count | 0.039 |
| 4 | `plate_x_n` | Horizontal location | 0.034 |
| 5 | `velo_diff_fb` | Speed gap vs. own fastball | 0.028 |
| 6 | `pfx_z` | Vertical movement (rise vs. drop) | 0.015 |
| 7 | `same_hand` | Same-handed matchup | 0.015 |
| 8 | `release_speed` | Velocity | 0.014 |
| … | `in_zone` | In strike zone (yes/no) | 0.0005 (last) |

`in_zone` ranks last only because `dist_from_zone` already contains the same information (distance = 0 means in the zone).
The per-feature method splits credit across correlated features, so use the grouped numbers below for "how much does location matter".

### Grouped permutation importance (`method = "grouped_permutation"`, `figures/interp_importance_grouped.png`)
All columns in a `FEATURE_GROUPS` group are shuffled together, using the same row permutation.

| group | PR-AUC drop |
|---|---|
| location (4 features) | 0.346 |
| context (balls, strikes, same hand) | 0.048 |
| stuff (11 features) | 0.047 |
| pitch type | 0.009 |

For the slides: where the pitch ends up matters about 7× more than what the pitch is (its stuff). This agrees with Stage 4's ablation
(location alone gets PR-AUC 0.546 and stuff alone gets 0.340). Shuffling all 11 stuff features together costs about as much as shuffling the count and handedness.

### Partial dependence (`figures/interp_pdp_*.png`)
Each plot shows the average predicted P(whiff | swing) as one feature is swept, on 5,000 test swings. There is an overall curve plus one per pitch family
(fastballs FF/SI/FC; breaking balls SL/ST/CU/KC/SV; offspeed CH/FS). Each family curve covers only that family's own 5th–95th percentile, so the plot doesn't extrapolate.
- `interp_pdp_dist_from_zone.png`: P(whiff) rises steeply once the pitch leaves the zone: 16% in the zone → 35% at 0.5 ft out → 67% at 1 ft out (overall).
  Breaking and offspeed pitches sit above fastballs at every distance. The observed test whiff rates (dots) follow the model curve.
- `interp_pdp_plate_z_norm.png`: a U shape. Swings at the middle of the zone whiff least (11%). P(whiff) rises below the zone (39% at a quarter-zone below
  the bottom, mostly breaking and offspeed) and above it (35% just above the top). At the top edge, fastballs (20%) overtake breaking balls, which is the "elevated heater".
  The sweep is consistent: moving the height also recomputes `in_zone` and `dist_from_zone` from each swing's own horizontal location and strike zone.
- `interp_pdp_velo_diff_fb.png`: speed contrast helps. Overall P(whiff) goes from 20% at the fastball's speed to 26% at 8–9 mph slower and 34% at 15 mph slower.
- `interp_pdp_pfx_z.png`: a modest effect. It is flat for most of the range, and fastballs with a lot of "rise" (> ~1.1 ft induced vertical movement) gain a few points (15% → 20%).
  The figure title no longer says that extra drop on breaking balls helps, because the curve doesn't show that. The breaking-ball curve actually rises slightly
  with *less* drop, probably because the model sees pfx_z alongside the speed and shape gaps, so don't sell that as a finding.
- `interp_pdp_strikes.png` (extra; strikes ranked #3): the same swings re-scored at 0, 1 and 2 strikes give 28% → 25% → 19%.
  Hitters shorten up with two strikes, so each two-strike *swing* misses less, even though pitchers get more chases overall.

Caveat for `dist_from_zone`: that curve sweeps the distance feature with `in_zone` tied to it, but leaves the plate coordinates fixed. So it reads as
"the model's response to the distance feature", not as a physical pitch moving. The plate-height curve and all the heatmaps are fully consistent.

## Part B: case studies
Every heatmap uses the same colour scale (0–70%, darker = more whiffs). P(whiff) is conditional on a swing. Far-off corners show very high values,
but hitters almost never swing there, so each pitcher heatmap marks the best spot within 0.3 ft of the zone, which is the actionable one.
The box is the strike zone (plate ±0.83 ft including the ball radius, the same definition as `in_zone`), with thirds drawn in.

### 1. Pitcher: Paul Skenes (`player_name` = "Skenes, Paul", MLBAM 694973), `figures/case_pitcher_{FF,ST,CH}.png`
Why him: one of the best-known strikeout pitchers. High volume: 1,467 swings against him (8th most in the table). Seven pitch types.
He is right-handed, so `plate_x_n` already *is* the true catcher's view; no flip was needed. The axis is labelled "3B side = his arm side | 1B side = his glove side".
Setup: his top three pitch types by swings (FF 655, ST 185, CH 178). Each one uses his median stuff for that pitch, a 1-1 count, and his most common matchup,
left-handed batters (874 of 1,467 swings, so `same_hand = 0`). Zone height uses the median zone of the lefties he faced (1.62–3.20 ft).
LHB stand on the 1B side (the right side of each plot).

| pitch | median stuff | middle-middle | top edge | just above zone | bottom edge | just below zone | best spot near the zone |
|---|---|---|---|---|---|---|---|
| Four-seam (FF) | 96.9 mph, 13.0 in rise | 7% | 33% | 53% | 6% | 17% | 57%, up and to the arm side (high and away to a LHB) |
| Sweeper (ST) | 84.4 mph, −12.4 mph vs FB, 10 in glove-side | 13% | 33% | 56% | 38% | 58% | 73%, low and to the glove side (low and in to a LHB) |
| Changeup (CH) | 88.7 mph, −8.1 mph vs FB, 16 in arm-side run | 12% | 13% | 31% | 33% | 54% | 55%, just below the zone |

Slide takeaways:
- Four-seamer: live at the top. Over the middle it almost never misses (7%). At the top edge the miss chance quadruples (33%), and just above the zone it is 53%.
  At the bottom of the zone it is the worst pitch in his mix (6%), so keep it up.
- Sweeper: bury it. It is his best whiff pitch near the zone. It is already 38% at the knees and 58% just below them. Low glove-side chases reach 85%.
- Changeup: down, not up. It is flat in the zone (~12%) and only works below the knees (54% just under the zone). A high changeup (13% at the top edge) is a mistake.
- Together, the high fastball and the low sweeper/changeup make up the classic north-south plan, which the model found from the data alone.
- Actual whiff rates on these pitches in 2026: FF 27.2%, ST 28.1%, CH 34.8%.

### 2. Batter: Shohei Ohtani (MLBAM 660271), `figures/case_batter.png`
Name lookup: `pybaseball.playerid_reverse_lookup` failed in our environment (`BadZipFile` on its register download). The notebook falls back automatically to the
Chadwick register CSVs on GitHub (`chadwickbureau/register/data/people-*.csv`), which is the same source pybaseball uses.
Why him: the best-known hitter in baseball. High volume (1,097 swings), with an above-average whiff rate (28.9% vs. 23.0% league). He bats left.
Three panels:
1. His actual whiff rate by location (0.5 ft × ⅓-zone cells; cells with < 15 swings are blank; n printed in each cell).
2. The model's mean predicted P(whiff) for exactly those swings, in the same cells.
3. A model heatmap for a typical right-hander's four-seamer to him: the median stuff of the 269 RHP four-seamers he swung at (95.6 mph), at 1-1.
   It is built with `location_grid()` using his median `sz_bot`/`sz_top` (1.70–3.37 ft).

Frame: panels 1–2 use Statcast's raw `plate_x` (the true catcher's view, so no mirroring for anyone). Panel 3 is a RHP pitch, so `plate_x_n` = the catcher's view. All three panels line up, and Ohtani stands on the right.

Slide takeaways:
- The model gets the shape right: low in the middle of the zone, high below it. The cell-level correlation between actual and predicted is 0.83.
  Below-zone cells are 44–67% actual vs. 47–55% predicted.
- It under-predicts his level: on Aug–Sep test swings he whiffed 33.4%, but the model predicted 25.7% (PR-AUC 0.71 on his test swings, so ranking is still good).
  The model has no batter identity, so it predicts an average hitter's swing.
- Biggest miss: up and in (the high 1B-side cell, at or above the top of the zone). He actually whiffed 42% there (31 swings) vs. 18% predicted.
  The heart-high cell is similar: 32% actual vs. 11% predicted. That is a batter-specific hole a generic pitch model can't see. That's the pitch to attack him with,
  and it is the clearest argument for adding batter features (see limitations).
- Panel 3: against an average RHP heater he is nearly un-missable in the zone (5–7%). The misses come just above the zone (46%) and well below it.

## Known limitations (put on the "ready for real use?" slide)
- No pitch sequencing. Each pitch is scored on its own. The model doesn't know what came before (e.g. a changeup after three fastballs), so it can't value setup pitches.
- No deception or tunneling. It sees each pitch's release, movement and speed gap vs. the pitcher's *season-average* fastball. It does not see how two consecutive pitches
  look alike out of the hand, or arm-slot consistency.
- No batter-specific swing decisions or skill. There is no batter identity or batter history. The Ohtani study shows the cost: the location shape is right, but his
  level is under-predicted (26% vs. 33%) and his up-and-in hole is missed.
- Conditional on a swing. P(whiff | swing) is not P(whiff | pitch). Far-out-of-zone pitches score very high but rarely get swung at. To actually pick a target,
  combine this with a swing-probability model (P(swing) × P(whiff | swing)) and with run value.
- Heatmaps hold every other feature at the median and use a 1-1 count. Real pitches vary, and results at 0-2 or 3-1 will differ (strikes alone moves P(whiff) by ~9 points).
- Grid points outside where a pitch is ever thrown (e.g. a sweeper 1.5 ft to the arm side) are extrapolations.
- Ohtani's panels 1–2 use all his 2026 swings, and about 73% of them are from the training months (in-sample for the model). Test-only numbers are given above.
- The `dist_from_zone` PDP holds the plate coordinates fixed (see the Part A caveat). Permutation importance also breaks feature correlations, which is why the grouped version is reported.
- One season, with an Aug–Sep test window (inherited from Stages 2 and 4).

## Output files
- `results/importance.csv`: columns `feature, importance_mean, importance_std, method`. 19 rows `method="permutation"` + 4 rows `method="grouped_permutation"` (feature = group name).
- `figures/interp_importance.png`, `figures/interp_importance_grouped.png`
- `figures/interp_pdp_dist_from_zone.png`, `figures/interp_pdp_plate_z_norm.png`, `figures/interp_pdp_velo_diff_fb.png`, `figures/interp_pdp_pfx_z.png`, `figures/interp_pdp_strikes.png`
- `figures/case_pitcher_FF.png`, `figures/case_pitcher_ST.png`, `figures/case_pitcher_CH.png`
- `figures/case_batter.png`
- `notebooks/05_case_studies.ipynb` (executed), `handoff/05_case_studies.md`

All figures are PNG at 200 dpi, 16:9-friendly, and use plain-English labels. The colour palette was checked with a colorblind-safety validator, and the pitch-family lines also carry direct labels.
