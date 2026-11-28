"""Classify one URL with the saved Multilayer Perceptron."""
from inference.predictor import cli_predict

if __name__ == "__main__":
    cli_predict("mlp")
