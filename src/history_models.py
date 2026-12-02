"""Preprocessing for the optional fastball-history sensitivity check."""
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def history_pipeline(published, features):
    """Start a fresh fit with the published settings and a subset of the input columns."""
    model = clone(published)
    blocks = []
    for name, transformer, columns in model.named_steps["pre"].transformers:
        selected = [column for column in columns if column in features]
        if not selected:
            continue
        if name == "num" and not isinstance(model.named_steps["clf"], HistGradientBoostingClassifier):
            transformer = Pipeline([
                ("median", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", transformer),
            ])
        blocks.append((name, transformer, selected))
    model.set_params(pre__transformers=blocks)
    return model
