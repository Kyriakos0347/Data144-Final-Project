# Stage 3 — EDA (handoff)

## What was done
- `notebooks/02_eda.ipynb` (executed, outputs saved) reads Stage 2's `data/model_table.parquet` (337,138 swings).
  It also rebuilds the swing rows from `load_raw()` with `label_swings(add_features(raw)).dropna(ALL_FEATURES)`, keeping
  `description` for the outcome breakdown only. That gives the same 337,138 rows (asserted). Nothing in `data/` or `src/` was written.
- 6 figures, all PNG at 200 dpi and `figsize=(10, 5.6)` (16:9). Each has a large-type title that states its message,
  axis labels with units, and n shown where it matters. Colors: blue for fastballs / RHP / sequential magnitude,
  orange for whiffs / breaking & offspeed / LHP, gray for contact.

## Figures (slide-ready takeaways)

| File | Takeaway (one sentence for the slide) |
|---|---|
| `figures/eda_class_balance.png` | **23% of swings are whiffs**, so the classes are imbalanced (≈ 1 whiff per 3.3 contacts) and we judge models on PR-AUC/log loss, not accuracy. |
| `figures/eda_whiff_by_pitch_type.png` | **Breaking balls and offspeed pitches miss bats 1.8× as often as fastballs** (30.6% vs 17.0%), from the splitter (32.7%) down to the sinker (11.6%). |
| `figures/eda_whiff_by_count.png` | **Whiff rate falls as balls pile up (25% at 0 balls → 17% at 3 balls); strikes barely move it**, because behind in the count pitchers throw more fastballs in the zone. |
| `figures/eda_location_heatmap.png` | **Location dominates: 38% whiffs on swings outside the zone vs 13% inside.** Whiffs pile up below the zone and on the glove side, the same pattern for both hands mirrored. |
| `figures/eda_velo_movement.png` | **Four-seamers get more whiffs with more velocity and more "rise"** (induced vertical break): 26.5% at 97+ mph and 18+ in vs 14.4% under 93 mph and 14 in. |
| `figures/eda_handedness_flip.png` | **Mirroring lefties puts every pitch on one scale.** The average RHP–LHP gap in horizontal break drops from 18.9 in to 0.4 in, so one model can learn pitch shape for both hands. |

## Key numbers
**Class balance** (337,138 swings): ball in play 123,655 (36.7%), foul 128,568 (38.1%), foul tip 7,489 (2.2%, counted
as contact), swinging strike 73,526 (21.8%), swinging strike blocked 3,900 (1.2%). **Whiff 77,426 = 23.0%, contact 77.0%.**

**By pitch type** (types with ≥1,000 swings shown; FO 196, KN 97, CS 54, EP 7, FA 2 left off the chart):
FS 32.7% · KC 32.4% · SL 31.8% · CH 29.8% · ST 29.6% · CU 29.1% · SV 28.7% · FC 20.6% · FF 18.7% · SI 11.6%.
Fastballs (FF/SI/FC) 17.0% vs everything else 30.6% (1.8×).

**By count** (whiff rate):
| | 0 strikes | 1 strike | 2 strikes |
|---|---:|---:|---:|
| 0 balls | 24.4% | 25.4% | 25.4% |
| 1 ball | 23.0% | 24.3% | 24.0% |
| 2 balls | 19.8% | 20.7% | 21.2% |
| 3 balls | 13.3% (n=558) | 17.2% | 16.9% |
- Marginals: by balls 25.0 / 23.8 / 20.9 / 16.9%; by strikes 23.5 / 23.6 / 22.1%.
- Likely reason: at 3 balls, 68.6% of swings are on fastballs (vs 55.1% at 0 balls) and 68.3% are in the zone (vs 60.3%).
  Count acts largely *through* pitch mix and location, so expect a small marginal gain from `balls`/`strikes` in the ablation.

**Location:** in-zone 13.0%, out-of-zone 38.4% (RHP 12.9/38.5%, LHP 13.3/38.1%). Swings below the zone
(`plate_z_norm < 0`) are 17.9% of all swings and whiff 50.1% of the time. RHP 235,938 swings (22.9%), LHP 101,200 (23.0%);
LHP = 30% of swings. Bins are 0.2 ft × 0.125 zone-heights; cells with <40 swings are blank.

**Four-seamers** (106,982 swings, mean 94.9 mph, mean IVB 15.6 in):
- By velo: <92 14.7% · 92–94 16.5% · 94–96 18.6% · 96–98 20.7% · 98+ 25.0%
- By IVB: <13 in 15.8% · 13–15 16.7% · 15–17 19.0% · 17–19 20.4% · 19+ 23.3%
- 97+ mph & 18+ in: 26.5% (n=4,544); <93 mph & <14 in: 14.4% (n=7,322).

**Handedness flip** (mean horizontal break, in; RHP / LHP): raw SI −15.0/+15.2, CH −14.2/+13.9, FF −7.8/+7.9,
SL +3.5/−4.5, ST +13.4/−13.8. After mirroring all signs agree (e.g. FF −7.8/−7.9). Mean |RHP−LHP| gap 18.9 in → 0.4 in.

**Same-hand:** 23.7% same-hand vs 22.5% opposite-hand (not charted, small effect).

## Decisions
- Location heatmap uses true catcher's-view `plate_x` (rebuilt as `plate_x_n` with the lefty mirror undone), split by
  pitcher hand, so each panel shows what the catcher sees. Vertical axis is `plate_z_norm` (bottom/top of the batter's zone),
  and the box is the model's zone definition (±0.83 ft, 0–1).
- IVB = `pfx_z × 12` (Statcast `pfx_z` is already movement vs a spinless pitch, which is what "induced vertical break" means).
- Velo × IVB cells with <150 swings are left blank to avoid noisy corners.

## Known problems / caveats
- These are raw (marginal) rates, not causal effects. Count, pitch type and location are tangled together
  (see the count note above). The models and ablation (Stage 4) separate them.
- The velo/IVB chart ignores location. Some of the "rise" effect is pitchers throwing high-IVB fastballs up in the zone.
- One stray cell in the velo chart (98–99 mph, 10.5–12 in IVB) is dark because of a small sample just over the 150 cutoff.
- 3-0 has only 558 swings, so treat that cell loosely.

## Output files
- `figures/eda_class_balance.png`, `figures/eda_whiff_by_pitch_type.png`, `figures/eda_whiff_by_count.png`,
  `figures/eda_location_heatmap.png`, `figures/eda_velo_movement.png`, `figures/eda_handedness_flip.png`
- `notebooks/02_eda.ipynb` (executed with outputs; runs in ~1 min from `notebooks/`)
- `handoff/02_eda.md`
