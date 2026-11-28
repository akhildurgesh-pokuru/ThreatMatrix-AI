"""Model-agnostic global importance: the drop in validation average precision after shuffling."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def permutation_importance(backend, X: np.ndarray, y: np.ndarray, names: list[str],
                           repeats: int = 3, seed: int = 42, extra: dict | None = None) -> list[dict]:
    """One-hot TLD columns are shuffled together and reported as the single feature ``tld``."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        groups.setdefault("tld" if name.startswith("tld=") else name, []).append(i)
    extra = extra or {}
    baseline = average_precision_score(y, backend.score({"X": X, **extra}))
    rows = []
    work = X.copy()
    for name, cols in groups.items():
        drops = []
        for _ in range(repeats):
            order = rng.permutation(len(X))
            work[:, cols] = X[order][:, cols]
            drops.append(baseline - average_precision_score(y, backend.score({"X": work, **extra})))
        work[:, cols] = X[:, cols]
        rows.append({"feature": name, "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    return sorted(rows, key=lambda r: -r["importance"])
