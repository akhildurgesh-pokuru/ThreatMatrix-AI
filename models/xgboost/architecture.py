"""Gradient-boosted trees with a logistic objective (histogram construction)."""


def booster_params(config: dict, scale_pos_weight: float, seed: int, **params) -> dict:
    out = {k: config[k] for k in ("objective", "eval_metric", "tree_method", "device", "nthread")}
    out.update(params, scale_pos_weight=scale_pos_weight, seed=seed)
    return out
