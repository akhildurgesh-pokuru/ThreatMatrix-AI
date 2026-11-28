"""Classify one URL with the saved Hybrid CNN + BiLSTM."""
from inference.predictor import cli_predict

if __name__ == "__main__":
    cli_predict("cnn_bilstm")
