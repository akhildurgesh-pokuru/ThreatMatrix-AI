"""Classify one URL with the saved XGBoost."""
from inference.predictor import cli_predict

if __name__ == "__main__":
    cli_predict("xgboost")
