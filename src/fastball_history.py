"""Pregame fastball references for the optional historical-feature comparison."""
import numpy as np
import pandas as pd

from .features import FASTBALLS


def prior_fastball_averages(raw):
    """Use the pitcher's most frequent qualifying fastball on strictly earlier dates.

    All pitches count toward usage, including takes. Equal counts favor FF, SI,
    then FC. Each tracking measurement has its own denominator. A pitcher has
    no baseline on their first date, or before throwing a qualifying fastball.
    """
    keys = ["pitcher", "game_date"]
    by_type = keys + ["pitch_type"]
    measures = ["release_speed", "pfx_x_n", "pfx_z"]
    pitches = raw[by_type + ["release_speed", "pfx_x", "pfx_z", "p_throws"]].copy()
    pitches["game_date"] = pd.to_datetime(pitches["game_date"]).dt.normalize()
    fastballs = pitches.loc[pitches["pitch_type"].isin(FASTBALLS)].copy()
    fastballs["pfx_x_n"] = fastballs["pfx_x"] * np.where(fastballs["p_throws"] == "L", -1, 1)
    fastballs[measures] = fastballs[measures].astype("float64")

    priority = {"FF": 0, "SI": 1, "FC": 2}
    types = sorted(FASTBALLS, key=lambda name: (priority.get(name, len(priority)), name))
    calendar = pitches[keys].drop_duplicates().merge(pd.DataFrame({"pitch_type": types}), how="cross")
    groups = fastballs.groupby(by_type, observed=True)
    daily = pd.concat(
        [groups.size().rename("pitch_count"),
         groups[measures].sum().add_suffix("_sum"),
         groups[measures].count().add_suffix("_count")],
        axis=1,
    )
    history = calendar.join(daily, on=by_type).sort_values(by_type)
    today = history[daily.columns].fillna(0)
    through_today = today.groupby([history["pitcher"], history["pitch_type"]]).cumsum()
    history[daily.columns] = through_today - today

    history["pitch_type"] = pd.Categorical(history["pitch_type"], categories=types, ordered=True)
    primary = history.sort_values(
        keys + ["pitch_count", "pitch_type"], ascending=[True, True, False, True]
    ).drop_duplicates(keys).set_index(keys)
    averages = pd.DataFrame(index=primary.index)
    for name in measures:
        count = primary[name + "_count"]
        averages[name + "_fb"] = primary[name + "_sum"] / count.where(count > 0)
    return averages


def with_prior_fastball_gaps(swings, raw):
    """Keep the published swings and replace their three season-average differences."""
    averages = prior_fastball_averages(raw)
    dates = pd.to_datetime(swings["game_date"]).dt.normalize()
    row_keys = pd.MultiIndex.from_arrays([swings["pitcher"], dates], names=averages.index.names)
    references = averages.reindex(row_keys)
    result = swings.copy()
    for measure, gap in [("release_speed", "velo_diff_fb"), ("pfx_x_n", "pfx_x_diff_fb"),
                         ("pfx_z", "pfx_z_diff_fb")]:
        result[gap] = swings[measure].to_numpy(dtype=float, na_value=np.nan) - references[measure + "_fb"].to_numpy()
    return result
