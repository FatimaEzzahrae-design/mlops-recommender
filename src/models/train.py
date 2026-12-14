
import os
import json
import pickle
import yaml
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train_model(config):
    # Load processed data
    data_path = config["data"]["processed_path"]
    ratings = pd.read_csv(data_path)

    # Split data into training and testing sets
    train_data, test_data = train_test_split(
        ratings,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_seed"]
    )

    # Calculate the average rating for each movie
    movie_means = train_data.groupby("movie_id")["rating"].mean()

    # Predict ratings using the movie average
    predictions = test_data["movie_id"].map(movie_means)

    # Replace missing predictions with the global average
    global_mean = train_data["rating"].mean()
    predictions = predictions.fillna(global_mean)

    # Calculate RMSE
    rmse = mean_squared_error(
        test_data["rating"],
        predictions
    ) ** 0.5

    print(f"RMSE: {rmse:.4f}")

    # Save model
    os.makedirs("models", exist_ok=True)

    model = {
        "movie_means": movie_means.to_dict(),
        "global_mean": global_mean
    }

    with open("models/recommender.pkl", "wb") as file:
        pickle.dump(model, file)

    # Save metrics
    os.makedirs("reports", exist_ok=True)

    metrics = {"rmse": float(rmse)}

    with open("reports/metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Track experiment with MLflow
    mlflow.set_experiment("recommender-baseline")

    with mlflow.start_run(run_name="baseline-mean"):
        mlflow.log_params({
            "model_name": config["model"]["name"],
            "seed": config["model"]["seed"],
            "test_size": config["data"]["test_size"]
        })

        mlflow.log_metric("rmse", rmse)

        mlflow.log_artifact("models/recommender.pkl")
        mlflow.log_artifact("reports/metrics.json")

    print("Model saved to models/recommender.pkl")
    print("Metrics saved to reports/metrics.json")
    print("MLflow run completed.")


if __name__ == "__main__":
    config = load_config()
    train_model(config)
