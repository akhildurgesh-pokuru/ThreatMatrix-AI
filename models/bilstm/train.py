from models.bilstm.architecture import build
from training.callbacks import compile_model, fit_keras
from training.runner import run_cli

MODEL_ID = "bilstm"


def fit(ctx) -> dict:
    tok = ctx.data.tokenizer
    model = compile_model(build(ctx.config, tok.vocab_size, tok.max_len), ctx.config["learning_rate"])
    info = fit_keras(ctx, model, ctx.data.seq["train"].astype("int32"), ctx.data.seq["validation"].astype("int32"))
    return {"implementation": "Keras", "hyperparameters": {**ctx.config, "optimizer": "adam",
            "loss": "binary_crossentropy", "max_len": tok.max_len, "vocab_size": tok.vocab_size},
            "truncation_rate_train": tok.truncation_rate(ctx.data.urls["train"]), **info}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
