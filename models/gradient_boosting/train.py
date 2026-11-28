import joblib

from models.gradient_boosting.architecture import build
from training.runner import run_cli
from training.search import bounded_search

MODEL_ID = "gradient_boosting"


def fit(ctx) -> dict:
    def fit_fn(params, X, y):
        # Early stopping watches the domain-disjoint validation partition, not a random internal split.
        return build(ctx.config, seed=ctx.seed, **params).fit(
            X, y, X_val=ctx.data.X["validation"], y_val=ctx.data.y["validation"])

    params, search = bounded_search(ctx, ctx.config["candidates"], fit_fn,
                                    lambda m, X: m.predict_proba(X)[:, 1])
    model = fit_fn(params, ctx.data.X["train"], ctx.data.y["train"])
    joblib.dump(model, ctx.artifact, compress=3)
    return {"implementation": "sklearn.ensemble.HistGradientBoostingClassifier",
            "hyperparameters": {**params, "class_weight": ctx.config["class_weight"]}, "search": search,
            "best_iteration": int(model.n_iter_),
            "boosting_history": {"train_loss": [float(-v) for v in model.train_score_],
                                 "validation_loss": [float(-v) for v in model.validation_score_]}}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
