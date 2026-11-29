import pandas as pd
from src.config import models_dir
from src.config import Books_clean, Ratings_clean
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.collaborative import CollaborativeRecommender


def main():
    books = pd.read_csv(Books_clean, dtype={"ISBN": str})
    ratings = pd.read_csv(Ratings_clean, dtype={"ISBN": str})

    models_dir.mkdir(parents=True, exist_ok=True)

    recommender = ContentBasedRecommender()
    recommender.fit(books)
    recommender.save(models_dir / "content_based.joblib")

    Popularity = PopularityRecommender()
    Popularity.fit(ratings, books)
    Popularity.save(models_dir / "popularity.joblib")

    print("Training collaborative filtering (matrix factorization)...")
    Collaborative = CollaborativeRecommender()
    Collaborative.fit(ratings, books)
    Collaborative.save(models_dir / "collaborative.joblib")
    first, last = Collaborative.training_history[0], Collaborative.training_history[-1]
    print(f"Training RMSE: epoch {first['epoch']} = {first['train_rmse']:.4f} -> epoch {last['epoch']} = {last['train_rmse']:.4f}")

    print("Models saved to", models_dir)


if __name__ == "__main__":
    main()
