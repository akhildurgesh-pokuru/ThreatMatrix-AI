"""Classify one URL with the saved Random Forest."""
from inference.predictor import cli_predict

if __name__ == "__main__":
    cli_predict("random_forest")
