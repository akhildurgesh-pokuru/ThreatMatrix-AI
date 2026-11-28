import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from models.dual_input_hybrid.architecture import build
from training.callbacks import compile_model, fit_keras
from training.runner import run_cli

MODEL_ID = "dual_input_hybrid"


def fit(ctx) -> dict:
    tok = ctx.data.tokenizer
    scaler = StandardScaler().fit(ctx.data.X["train"])
    inputs = {p: (ctx.data.seq[p].astype("int32"), scaler.transform(ctx.data.X[p]).astype(np.float32))
              for p in ("train", "validation")}
    model = compile_model(build(ctx.config, tok.vocab_size, tok.max_len, inputs["train"][1].shape[1]),
                          ctx.config["learning_rate"])
    info = fit_keras(ctx, model, inputs["train"], inputs["validation"])
    joblib.dump(scaler, ctx.artifact.parent / f"{MODEL_ID}.scaler.joblib")
    return {"implementation": "Keras", "hyperparameters": {**ctx.config, "optimizer": "adam",
            "loss": "binary_crossentropy", "max_len": tok.max_len, "vocab_size": tok.vocab_size}, **info}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
