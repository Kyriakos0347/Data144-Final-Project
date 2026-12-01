# What Makes a Pitch Unhittable?
### Predicting swing-and-miss outcomes in MLB with Statcast — DATA 144 Final Project

**Team:** Matthew Baur, Kyriakos Sioukas, Daniel Rascher
**Due:** Wed Dec 2, 11:59pm (slides PDF + code zip on Gradescope)

## Question
Given a pitch the batter swung at, what is the probability it's a whiff — and which pitch
characteristics (stuff, location, context) drive that probability?

**Target (whiff = the batter swung and made no contact at all):**
- Only pitches the batter **swung** at are used. Takes (balls, called strikes, HBP) are removed.
- `whiff = 1`: `swinging_strike`, `swinging_strike_blocked`. The bat never touched the ball.
- `whiff = 0`: `foul`, `foul_tip`, `hit_into_play`. Any contact, however slight. A foul tip counts as
  contact because the bat touched the ball (`FOUL_TIP_IS_WHIFF = False` in `src/features.py`).
- Excluded: all bunt attempts (`foul_bunt`, `missed_bunt`, `bunt_foul_tip`) and `swinging_pitchout` (1 pitch).
  A bunt isn't a full swing.
- Result: 337,138 swings, 23.0% whiffs (2026 regular season).

## Layout
```
data/raw/              # Statcast pulls, one parquet per month (committed)
data/model_table.parquet
models/ results/ handoff/   # see CONTRACTS.md
notebooks/
  01_pull.ipynb        # pybaseball pull → data/statcast_raw.parquet
  02_eda.ipynb         # whiff rates by pitch type, location heatmaps
  03_features.ipynb    # build model table → data/model_table.parquet
  04_models.ipynb      # logistic regression, AdaBoost, MLP, (GBM) + feature-group ablation
  05_case_studies.ipynb# pitcher / batter whiff-probability heatmaps
src/features.py        # shared target + feature engineering (import this, don't copy-paste)
figures/               # exported plots for slides
```

## Setup
```bash
pip install -r requirements.txt
jupyter lab
```
**Read `CONTRACTS.md` first.** Run `01_pull` once on a laptop, commit `data/raw/`, then everyone works from the repo.

## Ground rules
- Split train/test **by date** (e.g. Apr–Jul train, Aug–Sep test), never random rows.
- No post-pitch columns as features (`launch_speed`, `events`, `estimated_*`, `delta_run_exp`, ...).
- Pull before you push; one person per notebook at a time to avoid merge conflicts.

## Known limitations
- **Cutter-first pitchers get an odd fastball baseline.** The "primary fastball" is whichever of
  four-seam (FF), sinker (SI) or cutter (FC) a pitcher threw most. For pitchers who throw the cutter most
  (e.g. Drew Rasmussen, Tanner Bibee, Chad Patrick), the cutter becomes the baseline, so their
  four-seamers show `velo_diff_fb` of +5 to +8 mph. That's real, but it reads oddly as "speed contrast."
  It affects roughly 1,500 of 337k swings, which is too few to move results. A fix would be to prefer FF/SI
  and fall back to FC only when a pitcher throws neither. Left as is because of the deadline.
- **Fastball baselines use the full season**, including the Aug–Sep test months. This isn't target leakage
  (no outcomes are used), but a stricter version would compute baselines from training months only.
- `in_zone` / `dist_from_zone` use a fixed plate half-width (0.83 ft) and Statcast's per-pitch batter zone
  estimates (`sz_top`/`sz_bot`). They agree with Statcast's own `zone` on 94.2% of swings; the
  disagreements are edge pitches.
- Rare pitch types (forkball, knuckleball, slow curve, eephus, position-player "FA") each have fewer than
  200 swings; eephus and FA appear only in the test months.
- The model sees each pitch on its own. It ignores pitch sequencing, tunneling/deception, and batter-specific
  swing tendencies.

