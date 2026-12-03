"""Pregame fastball baselines for the optional fastball-history check."""
import numpy as np
import pandas as pd

from .features import FASTBALLS


def prior_fastball_averages(raw):
    """Averages of each pitcher's most-used fastball, from earlier dates only.

    All pitches count toward usage, takes included. Ties go to FF, then SI, then
    FC. Each measurement has its own denominator. A pitcher has no baseline on
    their first date or before they have thrown a fastball.
    """
    keys = ["pitcher", "game_date"]
    by_type = keys + ["pitch_type"]
    cols = ["release_speed", "pfx_x_n", "pfx_z"]
    pitches = raw[by_type + ["release_speed", "pfx_x", "pfx_z", "p_throws"]].copy()
    pitches["game_date"] = pd.to_datetime(pitches["game_date"]).dt.normalize()
    fb = pitches.loc[pitches["pitch_type"].isin(FASTBALLS)].copy()
    fb["pfx_x_n"] = fb["pfx_x"] * np.where(fb["p_throws"] == "L", -1, 1)
    fb[cols] = fb[cols].astype("float64")

    order = {"FF": 0, "SI": 1, "FC": 2}
    types = sorted(FASTBALLS, key=lambda name: (order.get(name, len(order)), name))
    grid = pitches[keys].drop_duplicates().merge(pd.DataFrame({"pitch_type": types}), how="cross")
    grp = fb.groupby(by_type, observed=True)
    daily = pd.concat(
        [grp.size().rename("pitch_count"),
         grp[cols].sum().add_suffix("_sum"),
         grp[cols].count().add_suffix("_count")],
        axis=1,
    )
    hist = grid.join(daily, on=by_type).sort_values(by_type)
    today = hist[daily.columns].fillna(0)
    cum = today.groupby([hist["pitcher"], hist["pitch_type"]]).cumsum()
    hist[daily.columns] = cum - today

    hist["pitch_type"] = pd.Categorical(hist["pitch_type"], categories=types, ordered=True)
    top = hist.sort_values(
        keys + ["pitch_count", "pitch_type"], ascending=[True, True, False, True]
    ).drop_duplicates(keys).set_index(keys)
    avg = pd.DataFrame(index=top.index)
    for name in cols:
        cnt = top[name + "_count"]
        avg[name + "_fb"] = top[name + "_sum"] / cnt.where(cnt > 0)
    return avg


def with_prior_fastball_gaps(swings, raw):
    """Copy of the swings with the three season-average fastball gaps replaced."""
    avg = prior_fastball_averages(raw)
    dates = pd.to_datetime(swings["game_date"]).dt.normalize()
    idx = pd.MultiIndex.from_arrays([swings["pitcher"], dates], names=avg.index.names)
    refs = avg.reindex(idx)
    out = swings.copy()
    for col, gap in [("release_speed", "velo_diff_fb"), ("pfx_x_n", "pfx_x_diff_fb"),
                         ("pfx_z", "pfx_z_diff_fb")]:
        out[gap] = swings[col].to_numpy(dtype=float, na_value=np.nan) - refs[col + "_fb"].to_numpy()
    return out
