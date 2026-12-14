
import os
import yaml
import pandas as pd


def load_config(config_path="configs/config.yaml"):
    """Load project configuration."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_and_clean_data(config):
    """Load and clean MovieLens ratings."""
    raw_path = config["data"]["raw_path"]
    processed_path = config["data"]["processed_path"]

    ratings = pd.read_csv(
        raw_path,
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python"
    )

    # Remove duplicate user-movie ratings
    ratings = ratings.drop_duplicates(
        subset=["user_id", "movie_id"]
    )

    # Normalize ratings between 0 and 1
    ratings["rating"] = ratings["rating"] / 5.0

    # Create output directory if necessary
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)

    ratings.to_csv(processed_path, index=False)

    print(f"Cleaned data saved to: {processed_path}")
    print(f"Number of ratings: {len(ratings)}")
    print(ratings.head())


if __name__ == "__main__":
    config = load_config()
    load_and_clean_data(config)
