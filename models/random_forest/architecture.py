"""Random forest on the unscaled lexical features."""
from sklearn.ensemble import RandomForestClassifier


def build(config: dict, seed: int = 42, n_jobs: int = 6, **params) -> RandomForestClassifier:
    return RandomForestClassifier(class_weight=config["class_weight"], random_state=seed, n_jobs=n_jobs, **params)
