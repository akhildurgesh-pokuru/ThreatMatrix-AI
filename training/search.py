"""Bounded hyperparameter search, selected by validation average precision."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from training.experiment_tracker import Timer


def subsample(X, y, size: int | None, seed: int):
    if size is None or size >= len(y):
        return X, y
    index = np.random.default_rng(seed).choice(len(y), size, replace=False)
    return X[index], y[index]


def bounded_search(ctx, candidates: list[dict], fit_fn, score_fn, sample_size: int | None = None):
    """Fit each candidate and return (best_params, log). Without search, use the first candidate."""
    if not ctx.search_enabled or len(candidates) == 1:
        return dict(candidates[0]), []
    X, y = subsample(ctx.data.X["train"], ctx.data.y["train"], sample_size, ctx.seed)
    log = []
    for params in candidates:
        with Timer() as timer:
            model = fit_fn(dict(params), X, y)
        score = float(average_precision_score(ctx.data.y["validation"], score_fn(model, ctx.data.X["validation"])))
        log.append({"params": params, "validation_average_precision": score,
                    "seconds": round(timer.seconds, 1), "fit_samples": int(len(y))})
        print(f"  [{ctx.model_id}] {params} -> val AP {score:.5f} ({timer.seconds:.1f}s)", flush=True)
    best = max(log, key=lambda r: r["validation_average_precision"])
    return dict(best["params"]), log
