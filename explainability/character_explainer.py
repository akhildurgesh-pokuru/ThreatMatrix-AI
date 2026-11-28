"""Attributions for the neural models.

* Characters and URL segments: occlusion. The covered characters are replaced by
  the unknown token and the change in the model's logit is measured. A positive
  value means the original text pushed the output towards malicious.
* Numerical features: integrated gradients from the training-mean baseline.

These are sensitivity measurements of the model, not attention weights and not
causal statements about the URL.
"""
from __future__ import annotations

import re

import numpy as np

from preprocessing.url_parser import parse
from preprocessing.url_tokenizer import UNK_ID

_SEGMENT_RE = re.compile(r"[^./?=&_\-:@#%;+]+")


class LogitModel:
    """The pre-sigmoid output of a Keras backend (does not saturate like the probability)."""

    def __init__(self, backend):
        import keras
        last = backend.model.get_layer("malicious_probability")
        inputs = backend.model.inputs
        self.hidden = keras.Model(inputs[0] if len(inputs) == 1 else inputs, last.input)
        self.weights, self.bias = last.get_weights()

    def __call__(self, tensors) -> np.ndarray:
        return (np.asarray(self.hidden(tensors, training=False)) @ self.weights + self.bias).reshape(-1)


def url_part(url: str, start: int) -> str:
    p = parse(url, already_canonical=True)
    host_end = len(p.authority)
    if start < host_end:
        return "host"
    q = url.find("?")
    f = url.find("#")
    if f != -1 and start >= f:
        return "fragment"
    if q != -1 and start >= q:
        return "query"
    return "path"


def occlusion(logit_model: LogitModel, url: str, seq: np.ndarray, scaled_X: np.ndarray | None = None) -> dict:
    """``seq`` has shape (1, max_len). For the dual model the numeric input is held fixed."""
    length = min(len(url), seq.shape[1])
    spans = [(i, i + 1) for i in range(length)]
    segments = [m.span() for m in _SEGMENT_RE.finditer(url[:length])]
    variants = np.repeat(seq.astype(np.int32), 1 + len(spans) + len(segments), axis=0)
    for row, (a, b) in enumerate(spans + segments, start=1):
        variants[row, a:b] = UNK_ID
    inputs = variants if scaled_X is None else [variants, np.repeat(scaled_X, len(variants), axis=0)]
    logits = logit_model(inputs)
    delta = logits[0] - logits[1:]
    characters = [{"index": i, "char": url[i], "attribution": float(delta[i])} for i in range(length)]
    parts = []
    for (a, b), value in zip(segments, delta[length:]):
        parts.append({"text": url[a:b], "start": a, "end": b, "part": url_part(url, a), "attribution": float(value),
                      "direction": "towards malicious" if value > 0 else "towards benign" if value < 0 else "neutral"})
    parts.sort(key=lambda r: -abs(r["attribution"]))
    return {"characters": characters, "segments": parts, "analysed_characters": length,
            "truncated": len(url) > length, "logit": float(logits[0])}


def integrated_gradients(backend, scaled_X: np.ndarray, seq: np.ndarray | None = None,
                         steps: int = 64) -> tuple[np.ndarray, float]:
    """Attribution of the logit to each standardised feature; returns (values, baseline logit)."""
    import tensorflow as tf
    logit_model = LogitModel(backend)
    weights = tf.constant(logit_model.weights)
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32).reshape(-1, 1)
    path = tf.constant(alphas * scaled_X.astype(np.float32))
    with tf.GradientTape() as tape:
        tape.watch(path)
        inputs = path if seq is None else [tf.constant(np.repeat(seq, steps + 1, axis=0), tf.int32), path]
        out = tf.matmul(logit_model.hidden(inputs, training=False), weights)[:, 0] + logit_model.bias[0]
    grads = tape.gradient(out, path).numpy()
    average = (grads[:-1] + grads[1:]).mean(axis=0) / 2.0  # trapezoidal rule
    return scaled_X[0] * average, float(out[0])
