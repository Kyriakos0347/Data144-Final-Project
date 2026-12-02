import unittest

import numpy as np
import pandas as pd

from src.fastball_history import prior_fastball_averages, with_prior_fastball_gaps


class FastballHistoryTests(unittest.TestCase):
    def setUp(self):
        # Pitcher 1 ties FF and SI on day one and switches to SI on day two.
        rows = [
            (1, "2026-04-01", "SI", 94., -.7, 1., "R"),
            (1, "2026-04-01", "FF", 99., -.4, 1.5, "R"),
            (1, "2026-04-02", "SI", 96., -.9, np.nan, "R"),
            (1, "2026-04-02", "SI", 98., -1.1, .6, "R"),
            (1, "2026-04-03", "CH", 84., -1.2, .1, "R"),
            (2, "2026-04-01", "CH", 82., 1.1, .2, "L"),
            (2, "2026-04-02", "FC", 92., .4, .7, "L"),
            (2, "2026-04-03", "SL", 86., -.8, .1, "L"),
        ]
        self.raw = pd.DataFrame(rows, columns=[
            "pitcher", "game_date", "pitch_type", "release_speed", "pfx_x", "pfx_z", "p_throws"
        ])

    def test_only_earlier_dates_count(self):
        shuffled = self.raw.sample(frac=1, random_state=0)
        refs = prior_fastball_averages(shuffled)
        early = prior_fastball_averages(shuffled[shuffled.game_date < "2026-04-03"])
        pd.testing.assert_frame_equal(early, refs.loc[early.index])
        self.assertTrue(refs.loc[(1, pd.Timestamp("2026-04-01"))].isna().all())
        np.testing.assert_allclose(refs.loc[(1, pd.Timestamp("2026-04-02"))], [99., -.4, 1.5])
        np.testing.assert_allclose(refs.loc[(1, pd.Timestamp("2026-04-03"))], [96., -.9, .8])
        self.assertTrue(refs.loc[(2, pd.Timestamp("2026-04-02"))].isna().all())
        np.testing.assert_allclose(refs.loc[(2, pd.Timestamp("2026-04-03"))], [92., -.4, .7])

    def test_replacement_preserves_swing_order_and_other_columns(self):
        swings = pd.DataFrame({
            "pitcher": [2, 1, 1], "game_date": ["2026-04-03", "2026-04-01", "2026-04-03"],
            "release_speed": [86., 99., 84.], "pfx_x_n": [.8, -.4, -1.2], "pfx_z": [.1, 1.5, .1],
            "velo_diff_fb": [0.] * 3, "pfx_x_diff_fb": [0.] * 3, "pfx_z_diff_fb": [0.] * 3,
            "whiff": [1, 0, 1],
        }, index=[8, 3, 4])
        result = with_prior_fastball_gaps(swings, self.raw)
        gaps = ["velo_diff_fb", "pfx_x_diff_fb", "pfx_z_diff_fb"]
        pd.testing.assert_frame_equal(result.drop(columns=gaps), swings.drop(columns=gaps))
        np.testing.assert_allclose(result.loc[8, gaps].astype(float), [-6., 1.2, -.6])
        np.testing.assert_allclose(result.loc[4, gaps].astype(float), [-12., -.3, -.7])
        self.assertTrue(result.loc[3, gaps].isna().all())
        self.assertTrue(swings[gaps].eq(0).all().all())
