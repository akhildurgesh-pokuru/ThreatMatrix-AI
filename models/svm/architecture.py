"""StandardScaler -> linear support vector machine (scales to large data, unlike an RBF kernel)."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def build(config: dict, C: float = 1.0, seed: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LinearSVC(C=C, loss=config["loss"], dual=config["dual"], max_iter=config["max_iter"],
                                 class_weight=config["class_weight"], random_state=seed)),
    ])
