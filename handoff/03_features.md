# Stage 2 — Features (handoff)

## What was done
- Built `data/model_table.parquet` with `build_model_table(load_raw())` in `notebooks/03_features.ipynb`
  (executed, outputs saved). Written with `compression="zstd"`, `index=False`. **16.0 MB**, 337,138 rows × 29 columns.
- Validated it on the real 2026 data; every check is an `assert` in the notebook, so re-running it re-verifies everything.
- No constants in `src/features.py` were changed (feature lists, `FASTBALLS`, split dates, `SEED`, `RAW_COLS`,
  `FOUL_TIP_IS_WHIFF = False` all as before). Bug fixes only, listed below.

## Row counts at each step
| Step | Rows |
|---|---:|
| Raw regular-season pitches (§1) | 716,792 |
| − non-swings (`ball`, `called_strike`, `blocked_ball`, `automatic_ball`, `automatic_strike`, `hit_by_pitch`, `pitchout`) | −376,051 |
| − bunts (`foul_bunt` 1,551, `missed_bunt` 256, `bunt_foul_tip` 28) | −1,835 |
| − `swinging_pitchout` (not in WHIFF/CONTACT) | −1 |
| **= swings** | **338,905** |
| − missing Statcast tracking (NaN in pitch type / velo / spin / movement / location / zone) | −833 |
| − pitcher threw no FF/SI/FC all season (no fastball baseline) | −934 |
| **= model table** | **337,138** |

- Every one of the 16 `description` values in the raw data falls into exactly one group above (asserted).
- Target: whiff = `swinging_strike` + `swinging_strike_blocked` (77,645 raw); contact = `foul` + `hit_into_play` + **`foul_tip`**
  (261,260 raw). Foul tips count as **contact** (`FOUL_TIP_IS_WHIFF = False`), so put that on the Dataset slide.
- The 934 no-fastball rows come from 54 pitchers, almost all position players pitching (eephus `EP` 500, generic `FA` 360),
  plus a few knuckleball/other rows. Losing them is fine; they aren't real pitchers.
- Split: **train 228,581** swings (< 2026-08-01, whiff 23.1%) / **test 108,557** (≥ 2026-08-01, whiff 22.8%).
  No duplicate pitches on (`game_pk`, `at_bat_number`, `pitch_number`).

## Whiff rate
**Overall: 23.0%** of swings (77,426 / 337,138).

| Pitch type | Swings | Whiff rate | Mean velo vs. own fastball (mph) |
|---|---:|---:|---:|
| FF four-seam | 106,982 | 18.7% | +0.3 |
| SI sinker | 53,914 | 11.6% | +0.1 |
| SL slider | 44,991 | 31.8% | −8.3 |
| CH changeup | 39,843 | 29.8% | −7.7 |
| FC cutter | 27,983 | 20.6% | −3.1 |
| ST sweeper | 26,557 | 29.6% | −10.8 |
| CU curveball | 18,176 | 29.1% | −13.4 |
| FS splitter | 11,751 | 32.7% | −7.7 |
| KC knuckle-curve | 5,267 | 32.4% | −12.1 |
| SV slurve | 1,318 | 28.7% | −11.5 |
| FO forkball | 196 | 41.8% | −13.0 |
| KN knuckleball | 97 | 20.6% | −6.9 |
| CS slow curve | 54 | 35.2% | −21.0 |
| EP eephus | 7 | 14.3% | −30.8 |
| FA other/position-player | 2 | 50.0% | −13.0 |

Other quick facts for the slides: whiff rate is **38.4% on swings outside the zone vs 13.0% inside**; 22.5% opposite-hand vs
23.7% same-hand; 23.5 / 23.6 / 22.1% at 0 / 1 / 2 strikes.

## Validation results
| Check | Result |
|---|---|
| No NaN in `ALL_FEATURES` | ✅ 0 |
| Column order = `ID_COLS + [TARGET] + ALL_FEATURES` | ✅ |
| Dtypes per §2 (`whiff` int {0,1}, `game_date` datetime64, `pitch_type` string, rest numeric) | ✅ IDs stay `int64` |
| Whiff rate 20–30% | ✅ 23.0% |
| LHP flip: mean `pfx_x_n` same sign for L and R | ✅ SL +0.37 (L) / +0.29 (R); ST, CU, FF, SI, CH also match |
| `plate_z_norm` mostly in [−0.5, 1.5] | ✅ 97.2% (1st pct −0.67, median 0.44, 99th pct 1.38; the tail is low chase pitches in the dirt) |
| `velo_diff_fb` ≈ 0 for fastballs, negative for changeups | ✅ FF +0.3, SI +0.1, CH −7.7 |
| Every `description` value accounted for | ✅ |
| `in_zone` vs Statcast's own `zone` (1–9) | 94.2% agreement (different edge definitions, see limitations) |
| File < 95 MB | ✅ 16.0 MB |

## Feature definitions (plain English, for the slides)
All horizontal values are put in a **right-hander's frame**: left-handed pitchers are mirrored so that, for everyone,
**arm-side = negative x and glove-side = positive x** (catcher's view). So a slider (glove-side break) is positive and a
changeup or sinker (arm-side run) is negative, whichever hand throws it.

**Stuff: what the pitch does out of the hand**
- `release_speed`: velocity at release (mph).
- `release_spin_rate`: spin (rpm).
- `spin_axis`: direction of spin (degrees, 0–360); sets which way the ball moves.
- `pfx_x_n`: horizontal movement vs. a spinless pitch (ft), mirrored for lefties.
- `pfx_z`: vertical movement vs. a spinless pitch (ft); "rise" on four-seamers, drop on curves.
- `release_extension`: how far toward the plate the pitcher releases (ft).
- `release_pos_x_n`: horizontal release point (ft), mirrored for lefties.
- `release_pos_z`: release height (ft).
- `velo_diff_fb`: this pitch's speed minus the pitcher's **primary fastball** season average (mph). Measures speed contrast.
- `pfx_x_diff_fb`, `pfx_z_diff_fb`: horizontal and vertical movement minus the primary fastball's (ft). Measures shape contrast
  ("how different does this look from his fastball"). Primary fastball = whichever of four-seam/sinker/cutter he threw most.

**Location: where it crossed the plate**
- `plate_x_n`: horizontal plate location (ft from center), mirrored for lefties.
- `plate_z_norm`: height scaled to **this batter's** strike zone: 0 = bottom of zone, 1 = top.
- `in_zone`: 1 if the pitch was in the strike zone (plate ±0.83 ft incl. ball radius, between the batter's `sz_bot`/`sz_top`).
- `dist_from_zone`: distance outside the zone (ft); 0 if in the zone.

**Context**
- `balls`, `strikes`: count before the pitch.
- `same_hand`: 1 if pitcher and batter are same-handed (e.g. RHP vs RHB).

**Pitch type**
- `pitch_type`: Statcast pitch classification (FF, SL, CH, …), one-hot encoded in the model pipeline.

## Bugs fixed in `src/features.py` (functions only)
1. **Crash on real data** (flagged by Stage 1): pybaseball returns nullable `Int64`/`Float64`, so `(… == 0).astype(int)` hit
   `pd.NA` → `ValueError: cannot convert NA to integer`. Added `_to_numpy_dtypes()` at the top of `add_features`: nullable
   numerics become `float64` (NA → NaN, then dropped by `build_model_table` as intended); integer columns with no missing values
   stay `int64` so IDs (`game_pk`, `pitcher`, `batter`, …) and `balls`/`strikes` are still integers for joins. Also `same_hand`
   now treats a missing hand as 0 instead of crashing.
2. **Fastball baseline came from swings only.** `build_model_table` called `add_features(label_swings(raw))`, so the "season
   average primary fastball" was averaged over only the fastballs batters swung at (a biased subset that shifted the baseline
   by up to ~5 mph for some low-volume pitchers). Changed to `label_swings(add_features(raw))`: features are computed on all
   pitches and *then* filtered to swings. Row count is unchanged (337,138). Only the baseline values (`*_diff_fb`) moved.
   **Team: this is a judgment call. Revert that one line if you disagree.**
3. **Wrong comment:** it said lefties are mirrored "so arm-side is always positive x". In Statcast coordinates RHP arm-side is
   *negative* (RHP four-seam `pfx_x` ≈ −0.65 ft). The math was already right; only the comment was wrong. Fixed the comment so the
   slides don't describe the sign backwards.
4. Notebook now saves with `compression="zstd", index=False` per the contract (the old cell used defaults).

## Known limitations
- **Season-average baselines use the full season**, including August–September (test period). That's not target leakage, but a
  July train row's `velo_diff_fb` uses that pitcher's later fastballs. Effect is small (fastball velo is stable); mention it if asked.
  A stricter version would compute baselines from train-period pitches only.
- `in_zone` / `dist_from_zone` use a fixed plate half-width (0.83 ft) and the batter's per-pitch `sz_top`/`sz_bot`; they agree
  with Statcast's own `zone` on 94.2% of swings. Disagreements are edge pitches.
- `plate_z_norm` uses Statcast's per-pitch zone estimates for the batter, which are noisy.
- Odd-but-real values are kept: position players pitching (`release_speed` min 39 mph, `EP`/`FA` types), a few tiny spin rates.
  They're a negligible share of rows. Rare pitch types (FO, KN, CS, EP, FA, < 200 swings each) may want grouping into "other"
  in the model pipeline (Stage 4's call).
- `spin_axis` is circular (0° = 360°); it's left raw. Tree models handle it fine; for logreg, Stage 4 may want sin/cos.
- `same_hand` and `strikes` show small raw differences in whiff rate. Their value will show up in the ablation, not here.

## Output files
- `data/model_table.parquet` (16.0 MB)
- `notebooks/03_features.ipynb` (executed, with outputs)
- `src/features.py` (bug fixes above)
- `handoff/03_features.md`

## Stage 4 can start
Load with `pd.read_parquet("../data/model_table.parquet")`, use `ALL_FEATURES` / `NUMERIC` / `CATEGORICAL` / `TRAIN_END` /
`VALID_START` from `src.features`. Don't rebuild the table.
