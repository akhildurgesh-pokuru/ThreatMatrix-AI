"""Keras callbacks and the shared fit loop for all neural models."""
from __future__ import annotations

import json
import shutil

import keras
import numpy as np
import tensorflow as tf


def make_dataset(inputs, y, batch_size: int, shuffle: bool, seed: int, class_weights=None) -> tf.data.Dataset:
    """Efficient tf.data pipeline: sample-level shuffle, batching and prefetching."""
    y = np.asarray(y, np.float32).reshape(-1, 1)
    parts = (inputs, y)
    if class_weights is not None:
        weights = np.where(y.ravel() == 1, class_weights[1], class_weights[0]).astype(np.float32)
        parts = (inputs, y, weights)
    ds = tf.data.Dataset.from_tensor_slices(parts)
    if shuffle:
        ds = ds.shuffle(len(y), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


class HistoryFile(keras.callbacks.Callback):
    """Persists per-epoch metrics so that an interrupted run keeps its history."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def on_epoch_end(self, epoch, logs=None):
        history = json.loads(self.path.read_text()) if self.path.exists() else []
        history = [h for h in history if h["epoch"] < epoch + 1]
        history.append({"epoch": epoch + 1, **{k: float(v) for k, v in (logs or {}).items()},
                        "learning_rate": float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))})
        self.path.write_text(json.dumps(history, indent=1))


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="binary_crossentropy",
                  weighted_metrics=[],
                  metrics=[keras.metrics.BinaryAccuracy(name="accuracy"),
                           keras.metrics.AUC(curve="PR", name="pr_auc", num_thresholds=1000)])
    return model


def fit_keras(ctx, model: keras.Model, train_inputs, val_inputs) -> dict:
    """Train with early stopping, checkpoints, LR reduction and resume support.

    The best epoch is selected by validation PR-AUC (threshold independent and
    sensitive to the malicious class).
    """
    deep = ctx.profile["deep"]
    batch = int(ctx.config.get("batch_size") or deep["batch_size"])
    epochs = min(int(deep["epochs"]), int(ctx.config.get("max_epochs", 30)))
    ckpt = ctx.checkpoint_dir
    if not ctx.resume and ckpt.exists():
        shutil.rmtree(ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    best_path, history_path = ckpt / "best.keras", ckpt / "history.json"
    done = ckpt / "done.json"
    resumed_epochs = len(json.loads(history_path.read_text())) if history_path.exists() else 0
    if not (done.exists() and best_path.exists()):
        best_so_far = max((h["val_pr_auc"] for h in json.loads(history_path.read_text())), default=None) \
            if history_path.exists() else None
        train_ds = make_dataset(train_inputs, ctx.data.y["train"], batch, True, ctx.seed, ctx.class_weights)
        val_ds = make_dataset(val_inputs, ctx.data.y["validation"], batch, False, ctx.seed)
        model.fit(
            train_ds, validation_data=val_ds, epochs=epochs, verbose=2,
            callbacks=[
                keras.callbacks.BackupAndRestore(str(ckpt / "backup")),
                keras.callbacks.ModelCheckpoint(str(best_path), monitor="val_pr_auc", mode="max",
                                                save_best_only=True, initial_value_threshold=best_so_far),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
                keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=deep["patience"]),
                HistoryFile(history_path),
            ],
        )
        done.write_text("{}")
    best = keras.models.load_model(best_path)
    best.save(ctx.artifact)
    history = json.loads(history_path.read_text())
    best_epoch = max(history, key=lambda h: h["val_pr_auc"])["epoch"]
    lines: list[str] = []
    best.summary(print_fn=lambda s, **_: lines.append(s))
    return {"history": history, "best_epoch": best_epoch, "epochs_run": len(history), "batch_size": batch,
            "selection_metric": "val_pr_auc", "resumed_from_epoch": resumed_epochs,
            "parameters": int(best.count_params()), "model_summary": "\n".join(lines),
            "layers": [{"name": layer.name, "type": layer.__class__.__name__,
                        "output_shape": _shape(layer), "parameters": int(layer.count_params())}
                       for layer in best.layers]}


def _shape(layer) -> str:
    try:
        out = layer.output
    except (AttributeError, ValueError):
        return ""
    return str(tuple(out.shape))
