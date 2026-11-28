"""Classify one URL with the saved Character CNN."""
from inference.predictor import cli_predict

if __name__ == "__main__":
    cli_predict("cnn")
