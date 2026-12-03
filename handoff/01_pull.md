# Stage 1: Data pull (handoff)

## What was done
- Pulled the 2026 MLB season from Baseball Savant with `pybaseball.statcast()`, month by month, using the
  same code and date windows as `notebooks/01_pull.ipynb` (run as a script on a laptop, since cloud chats
  can't reach Savant), with the pybaseball cache enabled.
- Kept `game_type == "R"` only, subset to `RAW_COLS` (in that order), and wrote one parquet per month
  (`compression="zstd"`, `index=False`). The season is 2026, so no fallback is needed and `TRAIN_END`/`VALID_START` stay as is.

## Key numbers
| File | Rows (pitches) | Size | Dates | Game days |
|---|---:|---:|---|---:|
| `data/raw/statcast_2026_03.parquet` | 22,610 | 0.77 MB | 2026-03-25 → 03-31 | 7 |
| `data/raw/statcast_2026_04.parquet` | 117,333 | 3.91 MB | 04-01 → 04-30 | 30 |
| `data/raw/statcast_2026_05.parquet` | 121,779 | 4.07 MB | 05-01 → 05-31 | 31 |
| `data/raw/statcast_2026_06.parquet` | 115,920 | 3.86 MB | 06-01 → 06-30 | 30 |
| `data/raw/statcast_2026_07.parquet` | 109,421 | 3.66 MB | 07-01 → 07-31 | 28 |
| `data/raw/statcast_2026_08.parquet` | 123,373 | 4.12 MB | 08-01 → 08-31 | 31 |
| `data/raw/statcast_2026_09.parquet` | 106,356 | 3.57 MB | 09-01 → 09-27 | 27 |
| Total | 716,792 | 23.96 MB | 2026-03-25 → 2026-09-27 | 184 |

- 2,429 distinct games; 0 duplicate pitches on (`game_pk`, `at_bat_number`, `pitch_number`).
- Removed by the `R` filter: 18,994 spring-training (`S`) pitches in the March window and
  4,890 postseason (`F` 2,604, `D` 2,286) pitches in the Sept/Oct window.
- Rough train/test sizes (all pitches): train (`< 2026-08-01`) 487,063; test (`>= 2026-08-01`) 229,729.
- Swing-relevant `description` counts: swinging_strike 73,737; swinging_strike_blocked 3,908; foul 129,126;
  hit_into_play 124,620; foul_tip 7,514; bunts (foul_bunt 1,551, missed_bunt 256, bunt_foul_tip 28).

## Checks passed
- Every file < 95 MB (largest 4.12 MB).
- Columns exactly equal `RAW_COLS`, same order, in every file.
- `game_type` is only `"R"` in every file.

## Missing dates / errors
- No pull errors; no empty months.
- The only calendar gap inside the range is 2026-07-13 → 07-15 (All-Star break, no games scheduled).
- Nulls: ~0.37% of rows lack tracking (`pitch_type`, `release_speed`, `plate_x/z`, `pfx_*`, `sz_*`);
  `release_spin_rate` 0.53%, `spin_axis` 0.52%, `release_extension` 0.44%. `build_model_table` drops these via `dropna`.

## Notes for Stage 2: known problem
- Dtypes are what pybaseball returns: pandas nullable `Int64`/`Float64` for numerics, string for text,
  `game_date` already `datetime64[ns]`. `release_spin_rate`, `spin_axis`, `zone` are `Int64`.
- `build_model_table(load_raw())` currently crashes in `add_features` (`src/features.py`, the
  `in_zone` line): `ValueError: cannot convert NA to integer`. With nullable `Float64`, rows with missing
  `plate_x`/`plate_z`/`sz_*` give `pd.NA` in `dist_from_zone`, and `(... == 0).astype(int)` can't cast NA.
  The same applies to `same_hand` if `p_throws`/`stand` were ever null. Raw data follows §1 (original dtypes),
  so this is a Stage 2 bug fix. Suggested fix (no constants change): at the top of `add_features`, convert the
  numeric columns to plain float, e.g.
  `num = df.select_dtypes("number").columns; df[num] = df[num].astype("float64")`
  (NA → NaN; `dropna` in `build_model_table` then removes those rows as intended).
  Reproduced on pandas 3.0.5; nullable comparisons behave the same on pandas 2.x.
- `swinging_pitchout` (1 row) and `missed_bunt` are not in `WHIFF`/`CONTACT`, so they're excluded by `label_swings`.
