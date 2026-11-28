import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from models.mlp.architecture import build
from training.callbacks import compile_model, fit_keras
from training.runner import run_cli

MODEL_ID = "mlp"


def fit(ctx) -> dict:
    scaler = StandardScaler().fit(ctx.data.X["train"])
    train = scaler.transform(ctx.data.X["train"]).astype(np.float32)
    val = scaler.transform(ctx.data.X["validation"]).astype(np.float32)
    # A deep-learning profile may be short; the MLP is cheap, so allow its own epoch budget.
    if ctx.profile["name"] != "smoke":
        ctx.profile = {**ctx.profile, "deep": {**ctx.profile["deep"], "epochs": ctx.config["max_epochs"], "patience": 4}}
    model = compile_model(build(ctx.config, train.shape[1]), ctx.config["learning_rate"])
    info = fit_keras(ctx, model, train, val)
    joblib.dump(scaler, ctx.artifact.parent / f"{MODEL_ID}.scaler.joblib")
    return {"implementation": "Keras", "hyperparameters": {**ctx.config, "optimizer": "adam",
            "loss": "binary_crossentropy"}, **info}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
