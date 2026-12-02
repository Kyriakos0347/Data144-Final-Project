# Stage 6: Slides (handoff)

## What was done
- Built the presentation as a Slides artifact: **https://claude.ai/artifact/HtEYXp1LpGVfanaxqsUYzC**
  (15 slides, 16:9, speaker notes on every slide with the speaker's name).
- Every number and figure comes from `handoff/01–05`, `results/*.csv` and `figures/*.png`. Nothing was re-rounded:
  metrics use the 3-decimal values from `handoff/04_models.md` (Brier at 4), percentages as written in the handoffs.
- All five earlier handoffs were present, so there are **no placeholder slides**.
- PDF export: `day#_session#_what_makes_a_pitch_unhittable.pdf` (day/session numbers pending from the team).

## Slide list and speaker split

| # | Slide | Speaker | Figure / source |
|---|---|---|---|
| 1 | Title | Matthew | — |
| 2 | The question (23.0% of 337,138 swings are whiffs) | Matthew | README, 03_features |
| 3 | Stakeholders (pitchers, scouts, hitters, front offices) | Matthew | — |
| 4 | Data source and filtering funnel (716,792 → 337,138) | Matthew | 01_pull, 03_features |
| 5 | Target definition (whiff = swung, no contact; foul tips = contact) | Matthew | `eda_class_balance.png` |
| 6 | EDA: location (38.4% vs 13.0%) and pitch type (30.6% vs 17.0%) | Matthew → *transition* | `eda_location_heatmap.png`, `eda_whiff_by_pitch_type.png` |
| 7 | Feature engineering (19 features, 4 groups; lefty mirror 18.9 → 0.4 in) | Kyriakos | `eda_handedness_flip.png` |
| 8 | Methods: 4 models (HistGB background line), date-based split, metrics | Kyriakos | 04_models |
| 9 | Results table + no-skill row; HGB 0.595 ≈ 2.6× baseline 0.228; AdaBoost calibration | Kyriakos | `results/metrics.csv` |
| 10 | Ablation: location carries more predictive information than stuff | Kyriakos → *transition* | `model_ablation.png`, `results/ablation.csv` |
| 11 | Feature importance (grouped) + partial dependence numbers | Daniel | `interp_importance_grouped.png`, `results/importance.csv` |
| 12 | Pitcher case study: Paul Skenes FF / ST / CH | Daniel | `case_pitcher_{FF,ST,CH}.png` |
| 13 | Batter case study: Shohei Ohtani | Daniel | `case_batter.png` |
| 14 | Real-world readiness: limitations + what to solve first | Daniel | 04/05 limitations, checker notes |
| 15 | Conclusion + Q&A | Daniel | — |

**Timing (from the speaker notes):** Matthew ≈ 5.5 min (slides 1–6), Kyriakos ≈ 5 min (7–10), Daniel ≈ 6 min (11–15).
Total is close to 15–16 min, so trim a sentence or two per slide if a rehearsal runs long.

**Transitions** (one line, in the notes):
- End of slide 6 (Matthew → Kyriakos): "Kyriakos is going to show you how we turned these raw Statcast columns into features…"
- End of slide 10 (Kyriakos → Daniel): "I'll hand it to Daniel, who'll open up the model and show what it actually learned…"

## Checker notes applied
- HistGradientBoosting gets one background line on the Methods slide, framed as an extension of AdaBoost.
- PR-AUC always shown next to the no-skill baseline 0.228 (Methods, Results, Readiness, Conclusion).
- Ablation framed as "location carries more predictive information than stuff"; the chase/selection caveat is on the Readiness slide.
- AdaBoost calibration mentioned in one line on Results (scores squeezed into ~0.2–0.7).
- Whiff definition on slide 5 uses the README wording (foul tips count as contact).

## Known problems
- The Methods timeline bar is not drawn to scale (July is widened so its label fits).
- Pitcher heatmaps are small (three side by side); the full-size PNGs are in `figures/` if a question needs them.
- No-skill log loss and Brier are shown as "≈ 0.536" / "≈ 0.176", as written in `handoff/04_models.md`.

## Output files
- Slides artifact (link above), PDF export
- `handoff/06_slides.md`
