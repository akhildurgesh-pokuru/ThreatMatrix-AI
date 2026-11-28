"""StandardScaler -> L2-regularised logistic regression."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build(config: dict, C: float = 1.0, seed: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=C, solver=config["solver"], max_iter=config["max_iter"],
                                          class_weight=config["class_weight"], random_state=seed)),
    ])
