"""Turn a calibrated probability into a binary prediction and a display risk band."""
from __future__ import annotations

RISK_LABELS = {"likely_safe": "Likely safe", "suspicious": "Suspicious", "likely_malicious": "Likely malicious"}


def predict_class(probability: float, threshold: float) -> str:
    return "malicious" if probability >= threshold else "benign"


def risk_level(probability: float, bands: dict) -> str:
    """ "Suspicious" is a display band, not a trained class: the dataset is binary."""
    if probability >= bands["malicious_from"]:
        return "likely_malicious"
    if probability >= bands["suspicious_from"]:
        return "suspicious"
    return "likely_safe"
