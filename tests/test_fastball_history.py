import unittest

import numpy as np
import pandas as pd

from src.fastball_history import prior_fastball_averages, with_prior_fastball_gaps


class FastballHistoryTests(unittest.TestCase):
    def setUp(self):
        # Pitcher 1 ties FF and SI on day one and switches to SI on day two.
        data = [
            (1, "2026-04-01", "SI", 94., -.7, 1., "R"),
            (1, "2026-04-01", "FF", 99., -.4, 1.5, "R"),
            (1, "2026-04-02", "SI", 96., -.9, np.nan, "R"),
            (1, "2026-04-02", "SI", 98., -1.1, .6, "R"),
            (1, "2026-04-03", "CH", 84., -1.2, .1, "R"),
            (2, "2026-04-01", "CH", 82., 1.1, .2, "L"),
            (2, "2026-04-02", "FC", 92., .4, .7, "L"),
            (2, "2026-04-03", "SL", 86., -.8, .1, "L"),
        ]
        self.raw = pd.DataFrame(data, columns=[
            "pitcher", "game_date", "pitch_type", "release_speed", "pfx_x", "pfx_z", "p_throws"
        ])

    def test_only_earlier_dates_count(self):
        shuf = self.raw.sample(frac=1, random_state=0)
        ref = prior_fastball_averages(shuf)
        before = prior_fastball_averages(shuf[shuf.game_date < "2026-04-03"])
        pd.testing.assert_frame_equal(before, ref.loc[before.index])
        self.assertTrue(ref.loc[(1, pd.Timestamp("2026-04-01"))].isna().all())
        np.testing.assert_allclose(ref.loc[(1, pd.Timestamp("2026-04-02"))], [99., -.4, 1.5])
        np.testing.assert_allclose(ref.loc[(1, pd.Timestamp("2026-04-03"))], [96., -.9, .8])
        self.assertTrue(ref.loc[(2, pd.Timestamp("2026-04-02"))].isna().all())
        np.testing.assert_allclose(ref.loc[(2, pd.Timestamp("2026-04-03"))], [92., -.4, .7])

    def test_replacement_preserves_swing_order_and_other_columns(self):
        sw = pd.DataFrame({
            "pitcher": [2, 1, 1], "game_date": ["2026-04-03", "2026-04-01", "2026-04-03"],
            "release_speed": [86., 99., 84.], "pfx_x_n": [.8, -.4, -1.2], "pfx_z": [.1, 1.5, .1],
            "velo_diff_fb": [0.] * 3, "pfx_x_diff_fb": [0.] * 3, "pfx_z_diff_fb": [0.] * 3,
            "whiff": [1, 0, 1],
        }, index=[8, 3, 4])
        res = with_prior_fastball_gaps(sw, self.raw)
        gapcols = ["velo_diff_fb", "pfx_x_diff_fb", "pfx_z_diff_fb"]
        pd.testing.assert_frame_equal(res.drop(columns=gapcols), sw.drop(columns=gapcols))
        np.testing.assert_allclose(res.loc[8, gapcols].astype(float), [-6., 1.2, -.6])
        np.testing.assert_allclose(res.loc[4, gapcols].astype(float), [-12., -.3, -.7])
        self.assertTrue(res.loc[3, gapcols].isna().all())
        self.assertTrue(sw[gapcols].eq(0).all().all())
