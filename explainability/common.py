from __future__ import annotations

from preprocessing.feature_schema import FEATURE_BY_NAME


def describe(feature: str) -> str:
    if feature.startswith("tld="):
        return f"Whether the top-level domain is '{feature[4:]}'"
    item = FEATURE_BY_NAME.get(feature)
    return item.description if item else feature


def attribution_items(names, values, attributions, top_k: int | None = 15) -> list[dict]:
    """Structured, ranked per-feature attributions (positive pushes towards malicious)."""
    rows = [{"feature": n, "value": float(v), "attribution": float(a),
             "direction": "towards malicious" if a > 0 else "towards benign" if a < 0 else "neutral",
             "description": describe(n)}
            for n, v, a in zip(names, values, attributions)]
    rows.sort(key=lambda r: -abs(r["attribution"]))
    return rows[:top_k] if top_k else rows
