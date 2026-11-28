"""Classify one URL with the saved Logistic Regression."""
from inference.predictor import cli_predict

if __name__ == "__main__":
    cli_predict("logistic_regression")
