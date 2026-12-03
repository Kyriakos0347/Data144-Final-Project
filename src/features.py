"""Target definition and feature engineering for the whiff model.

From a notebook:
    import sys; sys.path.append("..")
    from src.features import build_model_table, FEATURE_GROUPS
"""
import numpy as np
import pandas as pd

WHIFF = {"swinging_strike", "swinging_strike_blocked"}
CONTACT = {"foul", "hit_into_play"}
# Foul tips count as contact. Set True to count them as whiffs instead.
FOUL_TIP_IS_WHIFF = False

FASTBALLS = {"FF", "SI", "FC"}

# Columns that leak the outcome. Don't use these as features.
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
    """Keep swings only (no bunts) and add the 0/1 `whiff` target."""
    whiff = set(WHIFF) | ({"foul_tip"} if FOUL_TIP_IS_WHIFF else set())
    contact = set(CONTACT) | (set() if FOUL_TIP_IS_WHIFF else {"foul_tip"})
    sw = df[df["description"].isin(whiff | contact)].copy()
    sw["whiff"] = sw["description"].isin(whiff).astype(int)
    return sw


def _to_numpy_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """pybaseball gives nullable dtypes (Int64/Float64). Comparisons on those return pd.NA
    and break .astype(int), so convert to numpy dtypes. NA becomes NaN (dropped later in
    build_model_table) and int columns with no missing values stay int64 (IDs, counts)."""
    df = df.copy()
    for c in df.columns:
        dt = df[c].dtype
        if isinstance(dt, pd.api.extensions.ExtensionDtype) and pd.api.types.is_numeric_dtype(dt):
            if pd.api.types.is_integer_dtype(dt) and not df[c].isna().any():
                df[c] = df[c].astype("int64")
            else:
                df[c] = df[c].astype("float64")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = _to_numpy_dtypes(df)
    # Mirror lefties so everyone is in the righty frame. Statcast x is the catcher's view,
    # so for a RHP arm-side movement/location is negative x and glove side is positive.
    flip = np.where(df["p_throws"] == "L", -1, 1)
    df["pfx_x_n"] = df["pfx_x"] * flip
    df["plate_x_n"] = df["plate_x"] * flip
    df["release_pos_x_n"] = df["release_pos_x"] * flip

    # Vertical location scaled to the batter's zone: 0 = bottom, 1 = top.
    df["plate_z_norm"] = (df["plate_z"] - df["sz_bot"]) / (df["sz_top"] - df["sz_bot"])

    # Plate is 17 in wide, so ~0.83 ft half-width counting the ball radius (~0.12 ft).
    half_w = 0.83
    dx = (df["plate_x"].abs() - half_w).clip(lower=0)
    dz = np.maximum(df["sz_bot"] - df["plate_z"], df["plate_z"] - df["sz_top"]).clip(lower=0)
    df["dist_from_zone"] = np.sqrt(dx ** 2 + dz ** 2)
    df["in_zone"] = (df["dist_from_zone"] == 0).astype(int)

    df["same_hand"] = (df["p_throws"] == df["stand"]).fillna(False).astype(int)

    # Gap from the pitcher's main fastball (season averages).
    fb = df[df["pitch_type"].isin(FASTBALLS)]
    top = (
        fb.groupby(["pitcher", "pitch_type"]).size().reset_index(name="n")
        .sort_values("n").drop_duplicates("pitcher", keep="last")[["pitcher", "pitch_type"]]
    )
    fb_avg = (
        fb.merge(top, on=["pitcher", "pitch_type"])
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
    """Turn raw Statcast pitches into one row per swing with the target and features."""
    # Build features on all pitches so each pitcher's fastball baseline is his full-season
    # average, not just the fastballs batters swung at. Then keep the swings.
    df = label_swings(add_features(raw))
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df[ID_COLS + [TARGET] + ALL_FEATURES].dropna(subset=ALL_FEATURES).reset_index(drop=True)


def location_grid(base_row: pd.Series, xs=None, zs=None, sz_bot=1.6, sz_top=3.4) -> pd.DataFrame:
    """Rows for a location heatmap.

    Copies `base_row` (one pitch's ALL_FEATURES) to every (plate_x_n, plate_z_norm) grid
    point and recomputes in_zone and dist_from_zone to match. The model leans heavily on
    those two, so don't move the location without updating them. sz_bot/sz_top are the
    batter's zone in feet; pass one batter's medians for a batter case study."""
    xs = np.linspace(-1.5, 1.5, 31) if xs is None else np.asarray(xs)
    zs = np.linspace(-0.5, 1.5, 31) if zs is None else np.asarray(zs)
    X, Z = np.meshgrid(xs, zs)
    g = pd.DataFrame([base_row[ALL_FEATURES]] * X.size).reset_index(drop=True)
    g["plate_x_n"] = X.ravel()
    g["plate_z_norm"] = Z.ravel()
    plate_z = sz_bot + g["plate_z_norm"] * (sz_top - sz_bot)
    dx = (g["plate_x_n"].abs() - 0.83).clip(lower=0)
    dz = np.maximum(sz_bot - plate_z, plate_z - sz_top).clip(lower=0)
    g["dist_from_zone"] = np.sqrt(dx ** 2 + dz ** 2)
    g["in_zone"] = (g["dist_from_zone"] == 0).astype(int)
    for c in NUMERIC:
        g[c] = g[c].astype("float64") if c not in ("in_zone", "balls", "strikes", "same_hand") else g[c].astype("int64")
    return g
