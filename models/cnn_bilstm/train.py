import json

import keras

from models.cnn_bilstm.architecture import build
from training.callbacks import compile_model, fit_keras, make_dataset
from training.runner import run_cli
from training.search import subsample

MODEL_ID = "cnn_bilstm"


def run_experiments(ctx, base: dict) -> tuple[dict, list]:
    """Bounded architecture trials. Results are cached so that a resumed run does not repeat them."""
    spec = ctx.config["experiments"]
    cache = ctx.checkpoint_dir / "experiments.json"
    ctx.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log = json.loads(cache.read_text()) if cache.exists() and ctx.resume else []
    tok = ctx.data.tokenizer
    X, y = subsample(ctx.data.seq["train"].astype("int32"), ctx.data.y["train"], spec["sample"], ctx.seed)
    val = make_dataset(ctx.data.seq["validation"].astype("int32"), ctx.data.y["validation"], 512, False, ctx.seed)
    for variant in spec["variants"][len(log):]:
        keras.utils.set_random_seed(ctx.seed)
        params = {**base, **variant}
        model = compile_model(build(params, tok.vocab_size, tok.max_len), params["learning_rate"])
        history = model.fit(make_dataset(X, y, ctx.profile["deep"]["batch_size"], True, ctx.seed, ctx.class_weights),
                            validation_data=val, epochs=spec["epochs"], verbose=0)
        score = float(max(history.history["val_pr_auc"]))
        log.append({"variant": variant, "validation_pr_auc": score, "parameters": int(model.count_params()),
                    "fit_samples": int(len(y)), "epochs": spec["epochs"]})
        cache.write_text(json.dumps(log))
        print(f"  [cnn_bilstm] variant {variant or 'baseline'} -> val PR-AUC {score:.5f}", flush=True)
    best = max(log, key=lambda r: r["validation_pr_auc"])
    return {**base, **best["variant"]}, log


def fit(ctx) -> dict:
    tok = ctx.data.tokenizer
    params = {k: v for k, v in ctx.config.items() if k != "experiments"}
    experiments = []
    if ctx.search_enabled:
        params, experiments = run_experiments(ctx, params)
        keras.utils.set_random_seed(ctx.seed)
    model = compile_model(build(params, tok.vocab_size, tok.max_len), params["learning_rate"])
    info = fit_keras(ctx, model, ctx.data.seq["train"].astype("int32"), ctx.data.seq["validation"].astype("int32"))
    return {"implementation": "Keras", "hyperparameters": {**params, "optimizer": "adam",
            "loss": "binary_crossentropy", "max_len": tok.max_len, "vocab_size": tok.vocab_size},
            "experiments": experiments, "truncation_rate_train": tok.truncation_rate(ctx.data.urls["train"]), **info}


if __name__ == "__main__":
    run_cli(MODEL_ID, fit)
