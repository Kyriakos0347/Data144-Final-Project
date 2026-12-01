"""Shared target definition and feature engineering for the swing-and-miss project.

Import from notebooks with:
    import sys; sys.path.append("..")
    from src.features import build_model_table, FEATURE_GROUPS
"""
import numpy as np
import pandas as pd

WHIFF = {"swinging_strike", "swinging_strike_blocked"}
CONTACT = {"foul", "hit_into_play"}
# TEAM DECISION: foul tips. Set True to count them as whiffs, False to count as contact.
FOUL_TIP_IS_WHIFF = False

FASTBALLS = {"FF", "SI", "FC"}

# Columns that leak the outcome — never use as features.
LEAKY = [
    "description", "events", "type", "launch_speed", "launch_angle", "hit_distance_sc",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle", "woba_value",
    "babip_value", "iso_value", "delta_run_exp", "delta_home_win_exp", "bb_type",
    "hc_x", "hc_y",
]

FEATURE_GROUPS = {
    "stuff": [
        "release_speed", "release_spin_rate", "spin_axis", "pfx_x_n", "pfx_z",
        "release_extension", "release_pos_x_n", "release_pos_z",
        "velo_diff_fb", "pfx_x_diff_fb", "pfx_z_diff_fb",
    ],
    "location": ["plate_x_n", "plate_z_norm", "in_zone", "dist_from_zone"],
    "context": ["balls", "strikes", "same_hand"],
    "pitch_type": ["pitch_type"],  # one-hot in the model pipeline
}


def label_swings(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only swings (no bunts) and add the binary `whiff` target."""
    whiff = set(WHIFF) | ({"foul_tip"} if FOUL_TIP_IS_WHIFF else set())
    contact = set(CONTACT) | (set() if FOUL_TIP_IS_WHIFF else {"foul_tip"})
    out = df[df["description"].isin(whiff | contact)].copy()
    out["whiff"] = out["description"].isin(whiff).astype(int)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Handedness normalization: mirror lefties so arm-side is always positive x.
    flip = np.where(df["p_throws"] == "L", -1, 1)
    df["pfx_x_n"] = df["pfx_x"] * flip
    df["plate_x_n"] = df["plate_x"] * flip
    df["release_pos_x_n"] = df["release_pos_x"] * flip

    # Vertical location scaled to the batter's zone: 0 = bottom, 1 = top.
    df["plate_z_norm"] = (df["plate_z"] - df["sz_bot"]) / (df["sz_top"] - df["sz_bot"])

    # Zone: plate is 17in wide (~0.83 ft half-width incl. ball radius ~0.12 ft).
    half_w = 0.83
    dx = (df["plate_x"].abs() - half_w).clip(lower=0)
    dz = np.maximum(df["sz_bot"] - df["plate_z"], df["plate_z"] - df["sz_top"]).clip(lower=0)
    df["dist_from_zone"] = np.sqrt(dx ** 2 + dz ** 2)
    df["in_zone"] = (df["dist_from_zone"] == 0).astype(int)

    df["same_hand"] = (df["p_throws"] == df["stand"]).astype(int)

    # Difference from the pitcher's primary fastball (season averages).
    fb = df[df["pitch_type"].isin(FASTBALLS)]
    primary = (
        fb.groupby(["pitcher", "pitch_type"]).size().reset_index(name="n")
        .sort_values("n").drop_duplicates("pitcher", keep="last")[["pitcher", "pitch_type"]]
    )
    fb_avg = (
        fb.merge(primary, on=["pitcher", "pitch_type"])
        .groupby("pitcher")[["release_speed", "pfx_x_n", "pfx_z"]].mean()
        .add_suffix("_fb")
    )
    df = df.merge(fb_avg, left_on="pitcher", right_index=True, how="left")
    df["velo_diff_fb"] = df["release_speed"] - df["release_speed_fb"]
    df["pfx_x_diff_fb"] = df["pfx_x_n"] - df["pfx_x_n_fb"]
    df["pfx_z_diff_fb"] = df["pfx_z"] - df["pfx_z_fb"]
    return df


ALL_FEATURES = [c for g in FEATURE_GROUPS.values() for c in g]
CATEGORICAL = ["pitch_type"]
NUMERIC = [c for c in ALL_FEATURES if c not in CATEGORICAL]
ID_COLS = ["game_date", "game_pk", "at_bat_number", "pitch_number",
           "pitcher", "batter", "player_name", "p_throws", "stand"]
TARGET = "whiff"
SEED = 144
TRAIN_END = "2026-08-01"   # train: game_date < TRAIN_END ; test: >= TRAIN_END
VALID_START = "2026-07-01" # tuning: fit on < VALID_START, validate on [VALID_START, TRAIN_END)

RAW_COLS = [
    "game_date", "game_pk", "game_type", "at_bat_number", "pitch_number", "pitcher", "batter",
    "player_name", "p_throws", "stand", "description", "pitch_type", "release_speed",
    "release_spin_rate", "spin_axis", "pfx_x", "pfx_z", "plate_x", "plate_z", "sz_top", "sz_bot",
    "release_extension", "release_pos_x", "release_pos_z", "balls", "strikes", "zone",
]


def load_raw(path="../data/raw") -> pd.DataFrame:
    """Read all monthly raw parquet files into one DataFrame."""
    import glob
    files = sorted(glob.glob(f"{path}/statcast_*.parquet"))
    assert files, f"no raw files in {path}"
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def build_model_table(raw: pd.DataFrame) -> pd.DataFrame:
    """raw Statcast pitches -> one row per swing with target + features."""
    df = add_features(label_swings(raw))
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df[ID_COLS + [TARGET] + ALL_FEATURES].dropna(subset=ALL_FEATURES).reset_index(drop=True)
