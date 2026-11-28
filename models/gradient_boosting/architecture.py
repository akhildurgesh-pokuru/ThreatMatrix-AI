"""Histogram-based gradient boosting (scikit-learn's scalable implementation)."""
from sklearn.ensemble import HistGradientBoostingClassifier


def build(config: dict, seed: int = 42, **params) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(class_weight=config["class_weight"], early_stopping=True,
                                          n_iter_no_change=config["early_stopping_rounds"],
                                          scoring="loss", random_state=seed, **params)
