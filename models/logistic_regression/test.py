"""Evaluate the saved Logistic Regression on the held-out test set (no retraining)."""
from evaluation.evaluate_all import cli_test

if __name__ == "__main__":
    cli_test("logistic_regression")
