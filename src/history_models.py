"""Preprocessing for the optional fastball-history sensitivity check."""
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def history_pipeline(published, features):
    """Unfitted copy of a published pipeline that only uses `features`."""
    pipe = clone(published)
    steps = []
    for name, tf, cols in pipe.named_steps["pre"].transformers:
        keep = [c for c in cols if c in features]
        if not keep:
            continue
        if name == "num" and not isinstance(pipe.named_steps["clf"], HistGradientBoostingClassifier):
            tf = Pipeline([
                ("median", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", tf),
            ])
        steps.append((name, tf, keep))
    pipe.set_params(pre__transformers=steps)
    return pipe
