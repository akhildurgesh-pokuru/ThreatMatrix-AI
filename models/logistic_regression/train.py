import joblib

from models.logistic_regression.architecture import build
from training.runner import run_cli
from training.search import bounded_search

MODEL_ID = "logistic_regression"


def fit(ctx) -> dict:
    def fit_fn(params, X, y):
        return build(ctx.config, seed=ctx.seed, **params).fit(X, y)

    params, search = bounded_search(ctx, ctx.config["candidates"], fit_fn,
                                    lambda m, X: m.decision_function(X))
    model = fit_fn(params, ctx.data.X["train"], ctx.data.y["train"])
    joblib.dump(model, ctx.artifact)
    clf = model.named_steps["classifier"]
    return {"implementation": "sklearn.linear_model.LogisticRegression",
            "hyperparameters": {**params, "solver": ctx.config["solver"], "penalty": "l2",
                                "class_weight": ctx.config["class_weight"], "max_iter": ctx.config["max_iter"]},
            "search": search,
            "convergence": {"iterations": int(clf.n_iter_[0]),
                            "converged": bool(clf.n_iter_[0] < ctx.config["max_iter"])}}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
