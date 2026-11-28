import xgboost as xgb

from models.xgboost.architecture import booster_params
from training.runner import run_cli
from training.search import bounded_search

MODEL_ID = "xgboost"


def fit(ctx) -> dict:
    y_train = ctx.data.y["train"]
    spw = float((y_train == 0).sum() / (y_train == 1).sum())  # imbalance ratio of the training partition
    dval = xgb.DMatrix(ctx.data.X["validation"], label=ctx.data.y["validation"])

    def fit_fn(params, X, y):
        history = {}
        booster = xgb.train(booster_params(ctx.config, spw, ctx.seed, **params), xgb.DMatrix(X, label=y),
                            num_boost_round=ctx.config["n_estimators"], evals=[(dval, "validation")],
                            early_stopping_rounds=ctx.config["early_stopping_rounds"],
                            evals_result=history, verbose_eval=False)
        booster.safeurl_history = history
        return booster

    params, search = bounded_search(ctx, ctx.config["candidates"], fit_fn,
                                    lambda m, X: m.predict(xgb.DMatrix(X), iteration_range=(0, m.best_iteration + 1)))
    model = fit_fn(params, ctx.data.X["train"], y_train)
    model.save_model(ctx.artifact)
    names = ctx.data.preprocessor.feature_names_
    gain = model.get_score(importance_type="gain")
    return {"implementation": "xgboost (native Booster API)",
            "hyperparameters": booster_params(ctx.config, spw, ctx.seed, **params), "search": search,
            "best_iteration": int(model.best_iteration), "rounds_trained": model.num_boosted_rounds(),
            "boosting_history": model.safeurl_history["validation"],
            "feature_importance_gain": {n: float(gain.get(f"f{i}", 0.0)) for i, n in enumerate(names)}}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
