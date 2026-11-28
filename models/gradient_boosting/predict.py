"""Classify one URL with the saved Gradient Boosting (HistGradientBoosting)."""
from inference.predictor import cli_predict

if __name__ == "__main__":
    cli_predict("gradient_boosting")
