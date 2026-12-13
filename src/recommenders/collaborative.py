"""
Collaborative filtering with matrix factorization on implicit feedback(0 or 1), trained with
stochastic gradient descent.

The model learns from (User-ID, ISBN, Book-Rating), but the question it answers is
"will this user read (choose) this book?", not "how many points will the user give?".

Training data:
    positive (target 1) : every book the user has rated, with any rating = "the user read it"
    negative (target 0) : random books for the same user = "probably not read"
                          (n_negatives random books for every positive)
    weight              : a positive with a high rating counts more (weight = rating / 10),
                          so a rating of 10 is a stronger signal than a rating of 2.

Prediction (match score between 0 and 1):
    score(u, b) = sigmoid(book_bias[b] + p_u . q_b)

p_u : Every user u gets an embedding vector p_u (n_factors numbers)
q_b : Every book b gets an embedding vector q_b (n_factors numbers)
book_bias : how often this book is chosen in general (popular books get a higher bias)
p_u . q_b : dot product = how well the user's taste matches the book's profile
sigmoid   : turns any number into a value between 0 and 1 (a probability)

Training (stochastic gradient descent):
1. Start with small random vectors and zero biases.
2. Every epoch: take all positives and draw new random negatives.
3. For each (user, book, target): predict the score, compute error = target - score.
4. Move the bias and both vectors a small step in the direction that makes the error smaller.
5. Repeat for several epochs.

Implicit feedback instead of rating prediction (explicit feedback):
a model that predicts the rating gives the highest scores to books that only 2-3 people read
and all rated 10. In the offline evaluation such a model almost never found the books the
user chose next. Predicting "read or not read" avoids this problem.
"""

import joblib
import numpy as np
import pandas as pd
from src.config import TOP_K


# -----------------------------Sigmoid function-----------------------------------------------------
def sigmoid(x):
    """Turn any number into a value between 0 and 1. Clipping avoids overflow in np.exp."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# -----------------------------Collaborative filtering recommender----------------------------------
class CollaborativeRecommender:
    """Recommend books to a known user with implicit matrix factorization trained with SGD."""

    # -----------------------------Initialize hyperparameters---------------------------------------
    def __init__(self, n_factors=32, n_epochs=20, learning_rate=0.05, regularization=0.01,
                 n_negatives=8, use_rating_weight=True, batch_size=512, random_state=42):

        self.n_factors = n_factors                  # length of each embedding vector (how many hidden taste dimensions)
        self.n_epochs = n_epochs                    # number of passes over all training data
        self.learning_rate = learning_rate          # size of each correction step
        self.regularization = regularization        # penalty for big values, keeps embeddings small and prevents overfitting
        self.n_negatives = n_negatives              # random "not read" books per "read" book
        self.use_rating_weight = use_rating_weight  # True: a positive counts rating / 10, False: every positive counts 1
        self.batch_size = batch_size                # number of examples corrected together in one step
        self.random_state = random_state

        # Set in fit(). Empty arrays/dicts at the start instead of None.
        self.book_bias: np.ndarray = np.empty(0)
        self.user_factors: np.ndarray = np.empty((0, n_factors))  # matrix P: one row (embedding) per user
        self.book_factors: np.ndarray = np.empty((0, n_factors))  # matrix Q: one row (embedding) per book
        self.user_to_index: dict[str, int] = {}          # row number in P
        self.isbn_to_index: dict[str, int] = {}          # row number in Q
        self.index_to_isbn: np.ndarray = np.empty(0, dtype=object)  # row number in Q -> ISBN
        self.user_rated: dict[int, np.ndarray] = {}      # row number of user -> array of book rows the user has rated
        self.books: pd.DataFrame = pd.DataFrame()        # book metadata, one row per book of Q, same order
        self.title_keys: list[str] = []                  # cleaned title per book row, used to skip other editions
        self.training_history: list[dict] = []           # average training loss after every epoch


    # -----------------------------Check if fitted--------------------------------------------------
    @property
    def is_fitted(self):
        """True once fit() has filled the embedding matrices."""
        return self.user_factors.size > 0


    # -----------------------------Hyperparameters for logging--------------------------------------
    def get_params(self):
        """The training settings (hyperparameters), used for experiment logging."""
        return {
            "n_factors": self.n_factors,
            "n_epochs": self.n_epochs,
            "learning_rate": self.learning_rate,
            "regularization": self.regularization,
            "n_negatives": self.n_negatives,
            "use_rating_weight": self.use_rating_weight,
            "batch_size": self.batch_size,
            "random_state": self.random_state,
        }


    # -----------------------------Normalize user ID------------------------------------------------
    @staticmethod
    def normalize_user_id(user_id):
        return str(user_id).strip()


    # -----------------------------Fit: train embeddings with SGD-----------------------------------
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
        if self.use_rating_weight:
            positive_weights = ratings["Book-Rating"].to_numpy(dtype=np.float64) / 10.0
        else:
            positive_weights = np.ones(len(ratings))

        # Keep the metadata of the books in the same order as the rows of Q.
        self.books = books.set_index("ISBN").loc[isbns].reset_index()
        self.title_keys = [" ".join(str(t).strip().lower().split()) for t in self.books["Book-Title"]]

        # Books each user has already rated. These books are excluded from the recommendations.
        rated_lists: dict[int, list[int]] = {}
        for user_row, book_row in zip(user_rows, book_rows):
            rated_lists.setdefault(int(user_row), []).append(int(book_row))
        self.user_rated = {user: np.array(rows) for user, rows in rated_lists.items()}

        # Step 2: start values for gradient descent. Biases start at 0, embeddings start as small random numbers.
        rng = np.random.default_rng(self.random_state)
        n_users, n_books = len(user_ids), len(isbns)
        self.book_bias = np.zeros(n_books)
        self.user_factors = rng.normal(0, 0.1, size=(n_users, self.n_factors))
        self.book_factors = rng.normal(0, 0.1, size=(n_books, self.n_factors))

        # Step 3: gradient descent.
        self.training_history = []
        lr, reg = self.learning_rate, self.regularization
        n_positives = len(user_rows)

        for epoch in range(1, self.n_epochs + 1):
            # Every epoch: all positives (target 1) + new random negatives (target 0) for the same users.
            # A random negative book can sometimes be a book the user has read (small noise with ~9,000 books).
            negative_users = np.tile(user_rows, self.n_negatives)
            negative_books = rng.integers(0, n_books, size=n_positives * self.n_negatives)

            all_users = np.concatenate([user_rows, negative_users])
            all_books = np.concatenate([book_rows, negative_books])
            targets = np.concatenate([np.ones(n_positives), np.zeros(len(negative_users))])
            weights = np.concatenate([positive_weights, np.ones(len(negative_users))])

            order = rng.permutation(len(all_users))   # random order of all training examples
            total_loss = 0.0

            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                u, b, y, w = all_users[batch], all_books[batch], targets[batch], weights[batch]

                p_u = self.user_factors[u]          # embeddings of the users in this batch
                q_b = self.book_factors[b]          # embeddings of the books in this batch

                # predicted score between 0 and 1, then error = target (1 or 0) - score
                score = sigmoid(self.book_bias[b] + np.sum(p_u * q_b, axis=1))
                error = w * (y - score)

                # log loss: small when the score is close to the target, used only to follow the training
                total_loss += float(-np.sum(w * (y * np.log(score + 1e-10) + (1 - y) * np.log(1 - score + 1e-10))))

                # Move every value a small step so that the error becomes smaller.
                # The "- reg * value" part pulls values toward 0 (regularization).
                # np.add.at adds correctly even when the same user/book appears twice in a batch.
                np.add.at(self.book_bias, b, lr * (error - reg * self.book_bias[b]))
                np.add.at(self.user_factors, u, lr * (error[:, None] * q_b - reg * p_u))
                np.add.at(self.book_factors, b, lr * (error[:, None] * p_u - reg * q_b))

            self.training_history.append({"epoch": epoch, "train_loss": total_loss / len(order)})

        return self


    # -----------------------------Check known user-------------------------------------------------
    def is_known_user(self, user_id):
        """True if the user was in the training data (the model has an embedding for them)."""
        if not self.is_fitted:
            raise RuntimeError("The recommender has not been fitted.")
        if user_id is None:
            return False
        return self.normalize_user_id(user_id) in self.user_to_index


    # -----------------------------Predict match score----------------------------------------------
    def predict(self, user_id, isbn):
        """Match score (0-1) of one user for one book. None if user or book is unknown."""
        if not self.is_fitted:
            raise RuntimeError("The recommender has not been fitted. Call fit() before predict().")

        user_row = self.user_to_index.get(self.normalize_user_id(user_id))
        book_row = self.isbn_to_index.get(str(isbn).strip().upper())
        if user_row is None or book_row is None:
            return None

        return float(sigmoid(self.book_bias[book_row] + self.book_factors[book_row] @ self.user_factors[user_row]))


    # -----------------------------Recommend books for a user---------------------------------------
    def recommend(self, user_id, top_k=TOP_K, exclude_isbns=None):
        """
        Return the top_k books with the highest match score for this user, best first.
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

        # Match score of this user for every book at once (one dot product per book).
        scores = sigmoid(self.book_bias + self.book_factors @ self.user_factors[user_row])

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
                "score": round(float(scores[row]), 4),
            })

        return results


    # -----------------------------Save model-------------------------------------------------------
    def save(self, file_path):
        """Save the fitted recommender to a file."""
        if not self.is_fitted:
            raise RuntimeError("The collaborative recommender has not been fitted. Call fit() before save().")

        joblib.dump(self, file_path)


    # -----------------------------Load model-------------------------------------------------------
    @staticmethod
    def load(path):
        """Load a previously saved collaborative recommender object from a file."""
        return joblib.load(path)
