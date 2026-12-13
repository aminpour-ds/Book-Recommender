"""
Train the three recommenders on the cleaned data and save them in the models folder:
    models/content_based.joblib
    models/popularity.joblib
    models/collaborative.joblib

The FastAPI backend (api/main.py) loads these files at startup.

Run from the repository root (after python -m src.data_cleaning) with:
    python -m src.train_models
"""

import pandas as pd
from src.config import models_dir, content_based_model, popularity_model, collaborative_model
from src.config import Books_clean, Ratings_clean
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender


# -----------------------------Train and save all models--------------------------------------------
def main():
    books = pd.read_csv(Books_clean, dtype={"ISBN": str})
    ratings = pd.read_csv(Ratings_clean, dtype={"ISBN": str})

    models_dir.mkdir(parents=True, exist_ok=True)

    recommender = ContentBasedRecommender()
    recommender.fit(books)
    # The same paths from src/config.py are used by the API to load the models.
    recommender.save(content_based_model)

    Popularity = PopularityRecommender()
    Popularity.fit(ratings, books)
    Popularity.save(popularity_model)

    Collaborative = CollaborativeRecommender()
    Collaborative.fit(ratings, books)
    Collaborative.save(collaborative_model)
    first, last = Collaborative.training_history[0], Collaborative.training_history[-1]
    print(f"Training loss: epoch {first['epoch']} = {first['train_loss']:.4f} -> epoch {last['epoch']} = {last['train_loss']:.4f}")

    print("Models saved to", models_dir)


if __name__ == "__main__":
    main()
