import joblib

from models.random_forest.architecture import build
from training.runner import run_cli
from training.search import bounded_search

MODEL_ID = "random_forest"


def fit(ctx) -> dict:
    def fit_fn(params, X, y):
        return build(ctx.config, seed=ctx.seed, **params).fit(X, y)

    params, search = bounded_search(ctx, ctx.config["candidates"], fit_fn,
                                    lambda m, X: m.predict_proba(X)[:, 1], ctx.config["search_sample"])
    model = fit_fn(params, ctx.data.X["train"], ctx.data.y["train"])
    joblib.dump(model, ctx.artifact, compress=3)
    return {"implementation": "sklearn.ensemble.RandomForestClassifier",
            "hyperparameters": {**params, "class_weight": ctx.config["class_weight"]}, "search": search,
            "total_tree_nodes": int(sum(t.tree_.node_count for t in model.estimators_)),
            "feature_importance_gini": dict(zip(ctx.data.preprocessor.feature_names_,
                                                map(float, model.feature_importances_)))}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
