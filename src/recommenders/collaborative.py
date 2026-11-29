"""
Collaborative filtering with matrix factorization and Training (stochastic gradient descent).

The model learns from (User-ID, ISBN, Book-Rating).
The following equation has been used for prediction:
predicted(u, b) = global_mean + user_bias[u] + book_bias[b] + p_u . q_b

p_u : Every user u gets an embeddings vector p_u (n_factors numbers) 
q_b : Every book b gets an embeddings vector q_b (n_factors numbers)
global_mean : the average of all ratings in the training data
user_bias : how much this user rates above/below the average (generous people give high ratings to everything, while others are strict.)
book_bias : how much this book is rated above/below the average (Some books are simply better than others.)
p_u . q_b : dot product = how well the user's taste matches the book's profile

Training (stochastic gradient descent):
1. Start with small random vectors and zero biases.
2. For each known rating: predict it, compute error = real - predicted.
3. Move the biases and vectors a little bit in the direction that makes the error smaller.
4. Repeat over all ratings for several epochs.
"""

import joblib
import numpy as np
import pandas as pd
from src.config import TOP_K


class CollaborativeRecommender:
    """Recommend books to a known user with matrix factorization trained with gradient descent."""

    def __init__(self, n_factors=32, n_epochs=30, learning_rate=0.01,
                 regularization=0.2, batch_size=256, random_state=42):

        self.n_factors = n_factors           # length of each embedding vector (how many hidden)
        self.n_epochs = n_epochs             # how many times we go over all training ratings.
        self.learning_rate = learning_rate   # size of each correction step.
        self.regularization = regularization # penalty for big values, keeps embeddings small and prevents overfitting.
        self.batch_size = batch_size         # number of ratings that are corrected together in one step.
        self.random_state = random_state

        # Filled by fit(). Empty placeholders (not None) so the type checker knows the real types.
        self.global_mean: float = 0.0
        self.user_bias: np.ndarray = np.empty(0)
        self.book_bias: np.ndarray = np.empty(0)
        self.user_factors: np.ndarray = np.empty((0, n_factors))  # matrix P: one row (embedding) per user
        self.book_factors: np.ndarray = np.empty((0, n_factors))  # matrix Q: one row (embedding) per book
        self.user_to_index: dict[str, int] = {}          # row number in P
        self.isbn_to_index: dict[str, int] = {}          # row number in Q
        self.index_to_isbn: np.ndarray = np.empty(0, dtype=object)  # row number in Q -> ISBN
        self.user_rated: dict[int, np.ndarray] = {}      # row number of user -> array of book rows the user has rated
        self.books: pd.DataFrame = pd.DataFrame()        # book metadata, one row per book of Q, same order
        self.title_keys: list[str] = []                  # cleaned title per book row, used to skip other editions
        self.training_history: list[dict] = []           # training RMSE after every epoch


    @property
    def is_fitted(self):
        """True once fit() has filled the embedding matrices."""
        return self.user_factors.size > 0


    @staticmethod
    def normalize_user_id(user_id):
        return str(user_id).strip()


    def fit(self, ratings, books):
        """
        Learn user and book embeddings from the ratings table.
        ratings: DataFrame with User-ID, ISBN, Book-Rating
        books:   DataFrame with ISBN, Book-Title, Book-Author for showing the results
        """
        # prepare data
        missing_rating_columns = {"User-ID", "ISBN", "Book-Rating"} - set(ratings.columns)
        if missing_rating_columns:
            raise ValueError(f"Ratings data is missing columns: {missing_rating_columns}")

        missing_book_columns = {"ISBN", "Book-Title", "Book-Author"} - set(books.columns)
        if missing_book_columns:
            raise ValueError(f"Books data is missing columns: {missing_book_columns}")

        ratings = ratings[["User-ID", "ISBN", "Book-Rating"]].copy()
        ratings["User-ID"] = ratings["User-ID"].map(self.normalize_user_id)
        ratings["ISBN"] = ratings["ISBN"].astype(str).str.strip().str.upper()
        ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce")
        ratings = ratings.dropna(subset=["Book-Rating"])

        # Only books that have metadata can be shown to the user.
        books = books.copy()
        books["ISBN"] = books["ISBN"].astype(str).str.strip().str.upper()
        books = books.drop_duplicates(subset="ISBN", keep="first")
        ratings = ratings[ratings["ISBN"].isin(books["ISBN"])]

        if ratings.empty:
            raise ValueError("No ratings left to train the collaborative model.")

        # Step 1: give every user and every book a row number (an index in the embedding matrices).
        user_ids = sorted(ratings["User-ID"].unique())
        isbns = sorted(ratings["ISBN"].unique())
        self.user_to_index = {user_id: index for index, user_id in enumerate(user_ids)}
        self.isbn_to_index = {isbn: index for index, isbn in enumerate(isbns)}
        self.index_to_isbn = np.array(isbns, dtype=object)

        user_rows = ratings["User-ID"].map(self.user_to_index).to_numpy()
        book_rows = ratings["ISBN"].map(self.isbn_to_index).to_numpy()
        values = ratings["Book-Rating"].to_numpy(dtype=np.float64)

        # Keep the metadata of the books in the same order as the rows of Q.
        self.books = books.set_index("ISBN").loc[isbns].reset_index()
        self.title_keys = [" ".join(str(t).strip().lower().split()) for t in self.books["Book-Title"]]

        # Remember which books each user has already rated, so we never recommend them again.
        rated_lists: dict[int, list[int]] = {}
        for user_row, book_row in zip(user_rows, book_rows):
            rated_lists.setdefault(int(user_row), []).append(int(book_row))
        self.user_rated = {user: np.array(rows) for user, rows in rated_lists.items()}

        # Step 2: start values for Gradient Descent. Biases start at 0, embeddings start as small random numbers.
        rng = np.random.default_rng(self.random_state)
        n_users, n_books = len(user_ids), len(isbns)
        self.global_mean = float(values.mean())
        self.user_bias = np.zeros(n_users)
        self.book_bias = np.zeros(n_books)
        self.user_factors = rng.normal(0, 0.1, size=(n_users, self.n_factors))
        self.book_factors = rng.normal(0, 0.1, size=(n_books, self.n_factors))

        # Step 3: Gradient Descent. Every epoch goes over all ratings in a new random order.
        self.training_history = []
        lr, reg = self.learning_rate, self.regularization

        for epoch in range(1, self.n_epochs + 1):
            order = rng.permutation(len(values))     # random ordering of the indices for all training ratings

            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                u, b, r = user_rows[batch], book_rows[batch], values[batch]

                p_u = self.user_factors[u]          # embeddings of the users in this batch
                q_b = self.book_factors[b]          # embeddings of the books in this batch

                # calculate the prediction for each batch, then error = real rating - predicted rating
                prediction = (self.global_mean + self.user_bias[u] + self.book_bias[b]
                              + np.sum(p_u * q_b, axis=1))
                error = r - prediction

                # Move every value a small step so that the error becomes smaller in each batch.
                # The "- reg * value" part pulls values toward 0 (regularization).
                # np.add.at adds correctly even when the same user/book appears twice in a batch.
                np.add.at(self.user_bias, u, lr * (error - reg * self.user_bias[u]))
                np.add.at(self.book_bias, b, lr * (error - reg * self.book_bias[b]))
                np.add.at(self.user_factors, u, lr * (error[:, None] * q_b - reg * p_u))
                np.add.at(self.book_factors, b, lr * (error[:, None] * p_u - reg * q_b))

            # RMSE (root mean squared error) on the training ratings: lower = better fit.
            rmse = float(np.sqrt(np.mean((values - self._predict_rows(user_rows, book_rows)) ** 2)))
            self.training_history.append({"epoch": epoch, "train_rmse": rmse})

        return self


    def _predict_rows(self, user_rows, book_rows):
        """Predicted rating for pairs of (user row, book row)."""
        return (self.global_mean + self.user_bias[user_rows] + self.book_bias[book_rows]
                + np.sum(self.user_factors[user_rows] * self.book_factors[book_rows], axis=1))


    def is_known_user(self, user_id):
        """True if the user was in the training data (the model has an embedding for them)."""
        if not self.is_fitted:
            raise RuntimeError("The recommender has not been fitted.")
        if user_id is None:
            return False
        return self.normalize_user_id(user_id) in self.user_to_index


    def predict(self, user_id, isbn):
        """Predicted rating (1-10) of one user for one book. None if user or book is unknown."""
        if not self.is_fitted:
            raise RuntimeError("The recommender has not been fitted. Call fit() before predict().")

        user_row = self.user_to_index.get(self.normalize_user_id(user_id))
        book_row = self.isbn_to_index.get(str(isbn).strip().upper())
        if user_row is None or book_row is None:
            return None

        score = self._predict_rows(np.array([user_row]), np.array([book_row]))[0]
        return float(np.clip(score, 1, 10))   #  keeps the score between 1 and 10.


    def recommend(self, user_id, top_k=TOP_K, exclude_isbns=None):
        """
        Return the top_k books with the highest predicted rating for this user, best first.
        Books the user already rated (and other editions of the same title) are skipped.
        exclude_isbns: optional extra ISBNs that must not be recommended.
        Returns an empty list if the user is unknown (cold start).
        """
        if not self.is_fitted:
            raise RuntimeError("The recommender has not been fitted. Call fit() before recommend().")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        user_row = self.user_to_index.get(self.normalize_user_id(user_id)) if user_id is not None else None
        if user_row is None:
            return []

        # Predicted rating of this user for every book at once (one dot product per book).
        scores = (self.global_mean + self.user_bias[user_row] + self.book_bias
                  + self.book_factors @ self.user_factors[user_row])

        # Never recommend books the user already rated: give them the lowest possible score.
        rated_rows = self.user_rated.get(user_row, np.array([], dtype=int))
        scores[rated_rows] = -np.inf
        seen_titles = {self.title_keys[row] for row in rated_rows}

        if exclude_isbns:
            for isbn in exclude_isbns:
                row = self.isbn_to_index.get(str(isbn).strip().upper())
                if row is not None:
                    scores[row] = -np.inf

        ranked_rows = np.argsort(-scores)

        results = []
        for row in ranked_rows:
            if len(results) == top_k or scores[row] == -np.inf:
                break

            # Skip other editions of a title that was already rated or already recommended.
            if self.title_keys[row] in seen_titles:
                continue
            seen_titles.add(self.title_keys[row])

            book = self.books.iloc[row]
            image_url = book.get("Image-URL-M", "")
            if not isinstance(image_url, str):  # missing values (NaN) become ""
                image_url = ""
            results.append({
                "ISBN": book["ISBN"],
                "Book-Title": book["Book-Title"],
                "Book-Author": book["Book-Author"],
                "Image-URL-M": image_url,
                "predicted_rating": round(float(np.clip(scores[row], 1, 10)), 2),
            })

        return results


    def save(self, file_path):
        """Save the fitted recommender to a file."""
        if not self.is_fitted:
            raise RuntimeError("The collaborative recommender has not been fitted. Call fit() before save().")

        joblib.dump(self, file_path)


    @staticmethod
    def load(path):
        """Load a previously saved collaborative recommender object from a file."""
        return joblib.load(path)
