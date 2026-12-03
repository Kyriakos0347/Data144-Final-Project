import unittest

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.history_models import history_pipeline


class HistoryPreprocessingTests(unittest.TestCase):
    def test_median_uses_fitting_rows_and_gradient_boosting_keeps_missing_values(self):
        df = pd.DataFrame({"gap": [1., 3., np.nan, 7.], "other": [0, 0, 1, 1]})
        base = Pipeline([
            ("pre", ColumnTransformer([("num", StandardScaler(), ["gap", "other"])])),
            ("clf", LogisticRegression()),
        ])
        lr = history_pipeline(base, ["gap"]).fit(df, [0, 1, 0, 1])
        numstep = lr.named_steps["pre"].named_transformers_["num"]
        np.testing.assert_allclose(numstep.named_steps["median"].statistics_, [3.])
        self.assertTrue(np.isfinite(lr.predict_proba(pd.DataFrame({"gap": [np.nan]}))).all())
        self.assertFalse(hasattr(base.named_steps["pre"], "transformers_"))
        base.set_params(clf=HistGradientBoostingClassifier())
        hgb = history_pipeline(base, ["gap"])
        self.assertIsInstance(hgb.named_steps["pre"].transformers[0][1], StandardScaler)
