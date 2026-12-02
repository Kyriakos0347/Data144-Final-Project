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
        frame = pd.DataFrame({"gap": [1., 3., np.nan, 7.], "other": [0, 0, 1, 1]})
        template = Pipeline([
            ("pre", ColumnTransformer([("num", StandardScaler(), ["gap", "other"])])),
            ("clf", LogisticRegression()),
        ])
        fitted = history_pipeline(template, ["gap"]).fit(frame, [0, 1, 0, 1])
        numeric = fitted.named_steps["pre"].named_transformers_["num"]
        np.testing.assert_allclose(numeric.named_steps["median"].statistics_, [3.])
        self.assertTrue(np.isfinite(fitted.predict_proba(pd.DataFrame({"gap": [np.nan]}))).all())
        self.assertFalse(hasattr(template.named_steps["pre"], "transformers_"))
        template.set_params(clf=HistGradientBoostingClassifier())
        boosted = history_pipeline(template, ["gap"])
        self.assertIsInstance(boosted.named_steps["pre"].transformers[0][1], StandardScaler)
