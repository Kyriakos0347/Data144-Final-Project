# How much do future fastballs affect the result?

The primary model measures a pitch's speed and movement relative to the pitcher's most-used fastball over the full season. A coach reviewing a pitch in April would only have the fastballs thrown by then. We repeated the comparison with the pitcher's fastball history through the previous calendar date.

## What changed

For each pitcher and game date, count all earlier four-seamers, sinkers and cutters, including takes. Use the most frequently thrown type and average its velocity and horizontal and vertical movement. Each measurement uses its own count of available readings. On a pitcher's first appearance, the three differences can be missing. Histogram gradient boosting handles those values directly. The other models use medians learned from the fitting split.

The comparison keeps the same 337,138 modeled swings, 19 predictors and four July-tuned configurations. It fits on March 25–June 30 for July validation, then refits through July and scores 108,557 August–September swings. Histogram gradient boosting led July under both definitions. The published cohort still excludes pitchers who threw no qualifying fastball all season, so the sensitivity check applies to that cohort.

## Held-out average precision

| Model | Full season | Earlier game dates |
|---|---:|---:|
| Logistic regression | 0.5469 | 0.5466 |
| AdaBoost | 0.5717 | 0.5735 |
| Neural network | 0.5896 | 0.5907 |
| Histogram gradient boosting | 0.5946 | 0.5952 |

Location alone reached 0.5455 under both definitions. Pitch traits alone reached 0.3396 with the original feature definitions and 0.3387 using history. The difference between location and pitch traits is much larger than the change from historical fastball features.

## For the presentation

On slide 8, label the initial fitting window **March 25 through June 30**. On slide 14, a sentence captures the sensitivity check: “Using only fastballs the pitcher had already thrown moved test average precision from 0.5946 to 0.5952.” The Skenes and Ohtani maps in the presentation use the primary model.

For slide 13, the highlighted Ohtani location has 31 full-season swings. Five of its 12 held-out swings were misses. That small sample makes the location a scouting hypothesis. Across all 299 held-out swings, Ohtani missed 100 times.

Run [the comparison notebook](../notebooks/06_fastball_history.ipynb) from the notebooks directory using the scikit-learn version in [the recorded environment](../results/versions.json). It reads the published feature table, raw monthly files and model configurations, then displays the validation, test and feature-group comparisons.
