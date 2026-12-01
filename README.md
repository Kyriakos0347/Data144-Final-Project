# What Makes a Pitch Unhittable?
### Predicting swing-and-miss outcomes in MLB with Statcast — DATA 144 Final Project

**Team:** Matthew Baur, Kyriakos Sioukas, Daniel Rascher
**Due:** Wed Dec 2, 11:59pm (slides PDF + code zip on Gradescope)

## Question
Given a pitch the batter swung at, what is the probability it's a whiff — and which pitch
characteristics (stuff, location, context) drive that probability?

**Target:** `whiff = 1` if `description` ∈ {`swinging_strike`, `swinging_strike_blocked`},
`0` if `foul` / `hit_into_play`. Bunts dropped. `foul_tip` handling: see `src/features.py`
(decide as a team and note it on the Dataset slide).

## Layout
```
data/                  # Statcast pulls (parquet) — gitignored, regenerate with 01_pull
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
Run `01_pull` once (takes a while), then everyone works from the saved parquet.
Share `data/*.parquet` via Drive — it's too big for git.

## Ground rules
- Split train/test **by date** (e.g. Apr–Jul train, Aug–Sep test), never random rows.
- No post-pitch columns as features (`launch_speed`, `events`, `estimated_*`, `delta_run_exp`, ...).
- Pull before you push; one person per notebook at a time to avoid merge conflicts.
