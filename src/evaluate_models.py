
"""
Offline evaluation for the Book Recommendation System.
Run from the repository root with:
    python -m src.evaluate_models

Saves the reports (CSV) and the charts (src/plot_results.py) in the reports folder.

Models:
    1. Popularity
    2. Content-Based
    3. Collaborative Filtering

Evaluation protocol:
    - User-level train/test split
    - Relevance threshold = 8
    - 20% of liked titles held out per user
    - For each user, 2 books from the training set are selected as "seed books."
    - One query title per seed
    - All held-out titles are relevant for each user's queries
    - training titles are excluded from recommendations
    - Held-out interactions are excluded from popularity and collaborative training
    - Collaborative filtering ignores the seed title: it uses the user's training ratings,
      so both seed queries of a user get the same personalized list
"""

import math
import numpy as np
import pandas as pd
from ranx import Qrels, Run, evaluate
from src.config import TOP_K, Books_clean, Ratings_clean, REPORTS_DIR
from src.plot_results import run as plot_results_run
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.collaborative import CollaborativeRecommender


# -----------------------------Evaluation settings--------------------------------------------------
RANDOM_STATE = 42
RELEVANT_THRESHOLD = 8
TEST_SIZE = 0.20
SEEDS_PER_USER = 2
MIN_LIKED_TITLES = 4
MAX_EVAL_USERS = 1000
K_VALUES = sorted({5, 10, 20, int(TOP_K)})
METRICS = ["precision", "recall", "f1", "hit_rate", "mrr"]


# -----------------------------Normalize ISBN-------------------------------------------------------
def normalize_isbn(value):
    """Normalize ISBN while preserving it as a string."""
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


# -----------------------------Normalize title------------------------------------------------------
def normalize_title(value):
    """Normalize title for consistent title-level matching."""
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().lower().split())


# -----------------------------Validate and prepare data--------------------------------------------
def prepare_data(ratings, books):
    """Validate and prepare the datasets for ratings and books."""

    required_rating_columns = {"User-ID", "ISBN", "Book-Rating"}
    required_book_columns = {"ISBN", "Book-Title", "Book-Author", "Publisher"}

    missing_ratings = required_rating_columns - set(ratings.columns)
    missing_books = required_book_columns - set(books.columns)

    if missing_ratings:
        raise ValueError(f"Missing rating columns: {missing_ratings}")

    if missing_books:
        raise ValueError(f"Missing book columns: {missing_books}")

    ratings = ratings.copy()
    books = books.copy()

    ratings["User-ID"] = ratings["User-ID"].fillna("").astype(str).str.strip()
    ratings["ISBN"] = ratings["ISBN"].map(normalize_isbn)
    ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce")

    books["ISBN"] = books["ISBN"].map(normalize_isbn)

    for column in ["Book-Title", "Book-Author", "Publisher"]:
        books[column] = books[column].fillna("").astype(str).str.strip()

    ratings = ratings.dropna(subset=["Book-Rating"])
    ratings = ratings[
        (ratings["User-ID"] != "")
        & (ratings["ISBN"] != "")
        & (ratings["Book-Rating"] >= 1)
        & (ratings["Book-Rating"] <= 10)
    ].copy()

    books = books[
        (books["ISBN"] != "")
        & (books["Book-Title"] != "")
    ].drop_duplicates(subset="ISBN", keep="first").copy()

    valid_isbns = set(books["ISBN"])
    ratings = ratings[ratings["ISBN"].isin(valid_isbns)].copy()
    ratings = ratings.drop_duplicates(subset=["User-ID", "ISBN"], keep="last")

    if ratings.empty:
        raise ValueError("No valid rating records remain.")

    if books.empty:
        raise ValueError("No valid books remain.")

    return ratings.reset_index(drop=True), books.reset_index(drop=True)


# -----------------------------Title mappings (ISBN <-> title)--------------------------------------
def build_title_mappings(books):
    """
    Map ISBNs to normalized titles.
    If multiple ISBNs represent the same title, the first ISBN is used as ISBN.
    """

    isbn_to_title = {}
    title_to_isbn = {}

    for _, row in books.iterrows():
        isbn = normalize_isbn(row["ISBN"])
        title = normalize_title(row["Book-Title"])

        if not isbn or not title:
            continue

        isbn_to_title[isbn] = title
        title_to_isbn.setdefault(title, isbn)

    return isbn_to_title, title_to_isbn


# -----------------------------Train/test split and seed queries------------------------------------
def split_train_test_queries(ratings, isbn_to_title, title_to_isbn, threshold=RELEVANT_THRESHOLD, 
                     test_size=TEST_SIZE, seeds_per_user=SEEDS_PER_USER, min_liked_titles=MIN_LIKED_TITLES, 
                     max_users=MAX_EVAL_USERS, random_state=RANDOM_STATE
                     ):
    """
    Split each user's highly rated titles into train and test, then build the evaluation queries.
    Training: Used to select seed books. Each seed becomes one independent evaluation query.
    Test: Relevant books that the models should recommend.
    test_data: a set of (user_id, book_title) pairs reserved for testing. Those ratings are excluded from training so the model can't see the answers before evaluation.
    seed_queries: Each query has one user, one seed book, and the user's relevant held-out books.
    Returns: (seed_queries, test_data, split_summary)
    """

    if not 0 < test_size < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1.")

    rng = np.random.default_rng(random_state)

    # select the titles that users liked them and rated them more than threshold
    liked = ratings[ratings["Book-Rating"] >= threshold].copy()
    liked["_title_key"] = liked["ISBN"].map(isbn_to_title)
    liked = liked[liked["_title_key"].notna() & (liked["_title_key"] != "")]
    liked = liked.drop_duplicates(subset=["User-ID", "_title_key"], keep="first")

    # groups liked titles for every user with "User-ID", selects only the title column, and produces a dictionary
    liked_by_user = liked.groupby("User-ID")["_title_key"].apply(list).to_dict()

    # Finds users who have enough liked titles. A user is eligible only when they have at least "MIN_LIKED_TITLES" unique liked titles.
    # remove the duplicates and count the likes, it should be more than "MIN_LIKED_TITLES" to be eligible_users.
    required_titles = max(min_liked_titles, seeds_per_user + 1)
    eligible_users = []
    for user_id, titles in liked_by_user.items():
        distinct_titles = set(titles)   # each row of the dictionary is like 1: ["A", "B", "A", "C"], set() removes the duplicates.
        if len(distinct_titles) >= required_titles:
            eligible_users.append(user_id)

    eligible_users = sorted(eligible_users)


    # randomly select the eligible users in size=max_users
    if max_users is not None and len(eligible_users) > max_users:
        eligible_users = sorted(rng.choice(eligible_users, size=max_users, replace=False).tolist())

    seed_queries = []
    test_data = set()
    split_rows = []

    # processes one eligible user at a time. 
    for user_id in eligible_users:
        user_titles = sorted(set(liked_by_user[user_id]))
        shuffled_titles = rng.permutation(user_titles).tolist()  # randomize the order of user's liked titles.

        # for each user decide how many liked titles will be hidden as test books.
        n_test = max(1, math.ceil(len(user_titles) * test_size))   # guarantees that at least one title enters the test set
        n_test = min(n_test, len(user_titles) - seeds_per_user)   # ensures at least seeds_per_user titles remain in the training set

        # seprate test and train data for each user
        test_titles = shuffled_titles[:n_test]
        train_titles = shuffled_titles[n_test:]

        if len(train_titles) < seeds_per_user or not test_titles:
            continue

        # select seed_titles randomly from the train data for each user
        seed_titles = rng.choice(train_titles, size=seeds_per_user, replace=False).tolist()

        # get the ISBNs for the user's test data
        relevant_isbns = set()
        for title in test_titles:
            if title in title_to_isbn:
                isbn = title_to_isbn[title]
                relevant_isbns.add(isbn)

        if not relevant_isbns:
            continue

        # keep user's test data as pair (user_id, title) to hold these out of train data
        for title in test_titles:
            test_data.add((user_id, title))

        # per-seed evaluation : This loop creates one independent evaluation query for every seed title.
        for seed_number, seed_title in enumerate(seed_titles, start=1):
            query_id = f"user_{user_id}_seed_{seed_number}"

            seed_queries.append({
                "query_id": query_id,
                "user_id": user_id,
                "seed_number": seed_number,
                "query_title": seed_title,
                "query_isbn": title_to_isbn[seed_title],
                "relevant": relevant_isbns
            })

        # add one summary dictionary for the each user to split_rows. It is used to create the evaluation_split_summary.csv report.
        split_rows.append({
            "user_id": user_id,
            "total_liked_titles": len(user_titles),
            "training_titles": len(train_titles),
            "test_titles": len(test_titles),
            "number_of_seeds": len(seed_titles),
            "seed_titles": " | ".join(seed_titles),
            "test_titles_list": " | ".join(test_titles)
        })

    if not seed_queries:
        raise ValueError("No seed queries found. Check the threshold and minimum liked titles.")

    return seed_queries, test_data, pd.DataFrame(split_rows)


# -----------------------------Seen titles per user-------------------------------------------------
def build_user_seen_titles(ratings, isbn_to_title, test_data):
    """
    Returns titles that each user rated in training data.
    In the training data: 
        - excludes test titles.
        - excludes low-rated titles

    At the end all previously rated titles are excluded from recommendations.
    """

    seen_by_user = {}

    for row in ratings[["User-ID", "ISBN"]].itertuples(index=False):
        user_id, isbn = row
        title = isbn_to_title.get(normalize_isbn(isbn))

        if not title:
            continue

        if (user_id, title) in test_data:
            continue

        if user_id not in seen_by_user:
            seen_by_user[user_id] = set()

        seen_by_user[user_id].add(title)

    return seen_by_user


# -----------------------------Content-based recommendations----------------------------------------
def generate_content_recommendations(seed_queries, books, title_to_isbn, user_seen_titles, top_k):
    """
    Generate content-based recommendations. returns dictionaries containing ISBN and Book-Title.
    """

    Content_model = ContentBasedRecommender()
    Content_model.fit(books)

    recommendations_by_query = {}

    for seed_query in seed_queries:
        query_id = seed_query["query_id"]
        user_id = seed_query["user_id"]
        seed_title = normalize_title(seed_query["query_title"])

        seen_titles = user_seen_titles.get(user_id, set())
        candidate_k = min(len(books), top_k + len(seen_titles) + 1)

        candidate_items = Content_model.recommend(title=seed_query["query_title"], top_k=candidate_k)

        selected_isbns = []
        selected_titles = set(seen_titles)
        selected_titles.add(seed_title)

        for item in candidate_items:
            title = normalize_title(item.get("Book-Title"))

            if not title or title in selected_titles:
                continue

            canonical_isbn = title_to_isbn.get(title)

            if canonical_isbn is None:
                continue

            selected_titles.add(title)
            selected_isbns.append(canonical_isbn)

            if len(selected_isbns) >= top_k:
                break

        recommendations_by_query[query_id] = selected_isbns

    return recommendations_by_query


# -----------------------------Return Training ratings data without test data-----------------------
def prepare_ratings_train_data(ratings, isbn_to_title, test_data):
    """
    Remove every rating whose (user, title) pair is in the test set, so models that learn
    from ratings (popularity, collaborative) never see the answers they are tested on.
    The check is title-level: all editions (ISBNs) of a held-out title are removed for that user.
    """
    test_rating_mask = []
    for user_id, isbn in zip(ratings["User-ID"], ratings["ISBN"]):
        title = isbn_to_title.get(normalize_isbn(isbn))
        if isinstance(title, str) and title:
            is_test_rating = (user_id, title) in test_data   # checks whether this exact user/title pair exists in the test set. if yes, then return True.
        else:
            is_test_rating = False

        test_rating_mask.append(is_test_rating)

    test_rating_mask = pd.Series(
        test_rating_mask,
        index=ratings.index,
        dtype=bool
    )

    train_ratings = ratings.loc[~test_rating_mask].copy()

    if train_ratings.empty:
        raise ValueError("Training data is empty after removing held-out interactions.")

    return train_ratings


# -----------------------------Popularity recommendations-------------------------------------------
def generate_popularity_recommendations(seed_queries, ratings, books, isbn_to_title, title_to_isbn, 
                                        test_data, user_seen_titles, top_k
                                        ):
    """
    Fit popularity on training interactions only. All held-out user-title interactions are excluded 
    from training. The global popularity ranking is then filtered separately for each user.
    """
    train_ratings = prepare_ratings_train_data(ratings, isbn_to_title, test_data)

    Popularity_model = PopularityRecommender()
    Popularity_model.fit(train_ratings, books)

    # top_k=len(books): the full ranking is needed, because it is filtered separately for each user.
    popular_books = Popularity_model.recommend(top_k=len(books))

    global_ranked_titles = []
    global_seen_titles = set()

    for item in popular_books:
        isbn = normalize_isbn(item.get("ISBN"))
        title = isbn_to_title.get(isbn)
        
        # remove duplicate titles from the popular_books ranking.
        if not title or title in global_seen_titles:
            continue

        global_seen_titles.add(title)
        global_ranked_titles.append((title, title_to_isbn[title]))

    recommendations_by_query = {}

    for seed_query in seed_queries:
        query_id = seed_query["query_id"]
        user_id = seed_query["user_id"]
        seen_titles = user_seen_titles.get(user_id, set())

        selected = []
        # Remove the titles that the user has already seen.
        for title, canonical_isbn in global_ranked_titles:
            if title in seen_titles:
                continue

            selected.append(canonical_isbn)

            if len(selected) >= top_k:
                break

        recommendations_by_query[query_id] = selected

    return recommendations_by_query


# -----------------------------Collaborative filtering recommendations------------------------------
def generate_collaborative_recommendations(seed_queries, ratings, books, isbn_to_title, title_to_isbn,
                                           test_data, user_seen_titles, top_k):
    """
    Fit matrix factorization on training interactions only (the same train/test split as the
    other models; held-out user-title pairs are removed before training).
    Then recommend for each user from their own embedding. The seed title is not used, so
    every seed query of the same user gets the same ranked list.
    Returns the recommendations and the fitted model (its training_history can be logged).
    """
    train_ratings = prepare_ratings_train_data(ratings, isbn_to_title, test_data)

    Collaborative_model = CollaborativeRecommender()
    Collaborative_model.fit(train_ratings, books)

    recommendations_by_user = {}
    recommendations_by_query = {}

    for seed_query in seed_queries:
        query_id = seed_query["query_id"]
        user_id = seed_query["user_id"]

        # Compute each user's list once and reuse it for their other seed queries.
        if user_id not in recommendations_by_user:
            seen_titles = user_seen_titles.get(user_id, set())
            # Ask for extra candidates, because some are removed below (seen titles, other editions).
            candidate_k = min(len(books), top_k + len(seen_titles) + 1)
            candidate_items = Collaborative_model.recommend(user_id=user_id, top_k=candidate_k)

            selected_isbns = []
            selected_titles = set(seen_titles)

            for item in candidate_items:
                title = normalize_title(item.get("Book-Title"))

                if not title or title in selected_titles:
                    continue

                canonical_isbn = title_to_isbn.get(title)

                if canonical_isbn is None:
                    continue

                selected_titles.add(title)
                selected_isbns.append(canonical_isbn)

                if len(selected_isbns) >= top_k:
                    break

            recommendations_by_user[user_id] = selected_isbns

        recommendations_by_query[query_id] = recommendations_by_user[user_id]

    return recommendations_by_query, Collaborative_model


# -----------------------------Ranx qrels (relevant books)------------------------------------------
def build_qrels(seed_queries):
    """ Evaluation with RANX """
    qrels_dict = {}
    for seed_query in seed_queries:
        qrels_dict[seed_query["query_id"]] = {isbn: 1 for isbn in seed_query["relevant"]}

    return Qrels(qrels_dict)


# -----------------------------Ranx run (ranked recommendations)------------------------------------
def build_run(recommendations, model_name):
    """Convert ranked recommendations into ranx Run."""
    run_dict = {}
    for query_id, recommended_isbns in recommendations.items():
        unique_isbns = list(dict.fromkeys(recommended_isbns))

        if not unique_isbns:
            continue

        total = len(unique_isbns)
        run_dict[query_id] = {isbn: float(total - rank) for rank, isbn in enumerate(unique_isbns)}

    if not run_dict:
        raise ValueError(f"{model_name} generated no recommendations.")

    return Run(run_dict, name=model_name)


# -----------------------------Ranx evaluation------------------------------------------------------
def evaluate_run(model_name, seed_queries, recommendations, k_values=K_VALUES):
    """Calculate the mean of each ranx metric over all seed queries."""

    qrels = build_qrels(seed_queries)
    run = build_run(recommendations, model_name)

    metric_names = [f"{metric}@{k}" for k in k_values for metric in METRICS] # like: ["precision@5", "recall@5", "f1@5", "hit_rate@5", "mrr@5", "precision@10", "recall@10", "f1@10", "hit_rate@10", "mrr@10", ...]
    # evaluate() writes the mean score of each metric into run.mean_scores
    evaluate(qrels, run, metric_names, return_mean=True, make_comparable=True)

    rows = []

    n_users = len({seed_query["user_id"] for seed_query in seed_queries})

    for k in k_values:
        row = {
            "model": model_name,
            "k": k,
            "n_users": n_users,
            "n_seed_queries": len(seed_queries)
        }

        for metric in METRICS:
            name = f"{metric}@{k}"
            row[f"{metric}_mean"] = run.mean_scores[name]

        rows.append(row)

    return rows


# -----------------------------Sanity check of recommendations--------------------------------------
def validate_recommendations(model_name, seed_queries, recommendations, user_seen_titles, isbn_to_title, top_k):
    """
    Sanity check:
    - Check that recommendations contain no previously seen training titles
    - no duplicate title-level items.
    """

    seed_query_by_id = {seed_query["query_id"]: seed_query for seed_query in seed_queries}

    for query_id, recommended_isbns in recommendations.items():
        seed_query = seed_query_by_id[query_id]
        user_id = seed_query["user_id"]
        seen_titles = user_seen_titles.get(user_id, set())

        # Convert recommendation ISBNs to titles
        titles = [
            isbn_to_title.get(normalize_isbn(isbn), "")
            for isbn in recommended_isbns
        ]

        # Empty or unknown ISBN mappings are removed
        titles = [title for title in titles if title]
        # Check for duplicate titles
        if len(titles) != len(set(titles)):
            raise AssertionError(f"{model_name}: duplicate title in {query_id}")

        # Check for training leakage
        overlap = set(titles) & seen_titles

        # If a recommendation appears in the user's training-history titles, there is training leakage
        if overlap:
            raise AssertionError(f"{model_name}: training title leakage for {query_id}: {sorted(overlap)[:5]}")

        if len(recommended_isbns) > top_k:
            raise AssertionError(f"{model_name}: more than {top_k} recommendations for {query_id}")

    print(f"Sanity check passed: {model_name}")


# -----------------------------Print results table--------------------------------------------------
def print_results(results_df):
    """Print the mean of every metric per model and K as a table."""
    columns = ["model", "k"] + [f"{metric}_mean" for metric in METRICS]
    print("\n========== Evaluation Results ==========")
    print(results_df[columns].round(4).to_string(index=False))


# -----------------------------Main evaluation pipeline---------------------------------------------
def run() -> tuple[pd.DataFrame, pd.DataFrame, dict]:

    print("Loading cleaned data...")

    ratings = pd.read_csv(Ratings_clean, dtype={"ISBN": str})
    books = pd.read_csv(Books_clean, dtype={"ISBN": str})

    ratings, books = prepare_data(ratings, books)

    isbn_to_title, title_to_isbn = build_title_mappings(books)

    print("\nBuilding user-level train/test splits...")

    seed_queries, test_data, split_summary = split_train_test_queries(
        ratings=ratings,
        isbn_to_title=isbn_to_title,
        title_to_isbn=title_to_isbn
    )

    n_users = split_summary["user_id"].nunique()

    print(f"\nEvaluation users: {n_users}")
    print(f"Seed queries: {len(seed_queries)}")
    print(f"Seeds per user: {SEEDS_PER_USER}")
    print(f"Relevance threshold: {RELEVANT_THRESHOLD}")
    print(f"Test fraction: {TEST_SIZE:.0%}")
    print(f"K values: {K_VALUES}")

    # Build each user's training data.
    user_seen_titles = build_user_seen_titles(ratings=ratings, isbn_to_title=isbn_to_title, test_data=test_data)

    all_results = []

    max_k = max(K_VALUES)


    # -----------------------------Evaluate content-based model-------------------------------------
    print("\nEvaluating Content-Based model...")

    content_recommendations = generate_content_recommendations(
        seed_queries=seed_queries,
        books=books,
        title_to_isbn=title_to_isbn,
        user_seen_titles=user_seen_titles,
        top_k=max_k
    )

    validate_recommendations(
        model_name="content_based",
        seed_queries=seed_queries,
        recommendations=content_recommendations,
        user_seen_titles=user_seen_titles,
        isbn_to_title=isbn_to_title,
        top_k=max_k
    )

    all_results.extend(evaluate_run("content_based", seed_queries, content_recommendations))


    # -----------------------------Evaluate popularity model----------------------------------------
    print("\nEvaluating Popularity model...")

    popularity_recommendations = generate_popularity_recommendations(
        seed_queries=seed_queries,
        ratings=ratings,
        books=books,
        isbn_to_title=isbn_to_title,
        title_to_isbn=title_to_isbn,
        test_data=test_data,
        user_seen_titles=user_seen_titles,
        top_k=max_k
    )

    validate_recommendations(
        model_name="popularity",
        seed_queries=seed_queries,
        recommendations=popularity_recommendations,
        user_seen_titles=user_seen_titles,
        isbn_to_title=isbn_to_title,
        top_k=max_k
    )

    all_results.extend(evaluate_run("popularity", seed_queries, popularity_recommendations))


    # -----------------------------Evaluate collaborative model-------------------------------------
    print("\nEvaluating Collaborative Filtering model...")

    collaborative_recommendations, collaborative_model = generate_collaborative_recommendations(
        seed_queries=seed_queries,
        ratings=ratings,
        books=books,
        isbn_to_title=isbn_to_title,
        title_to_isbn=title_to_isbn,
        test_data=test_data,
        user_seen_titles=user_seen_titles,
        top_k=max_k
    )

    validate_recommendations(
        model_name="collaborative",
        seed_queries=seed_queries,
        recommendations=collaborative_recommendations,
        user_seen_titles=user_seen_titles,
        isbn_to_title=isbn_to_title,
        top_k=max_k
    )

    all_results.extend(evaluate_run("collaborative", seed_queries, collaborative_recommendations))

    # Training details of the models that learn with gradient descent, used by the experiment logging.
    # model name -> {"params": hyperparameters, "training_history": loss per epoch}
    collab_training_details = {
        "collaborative": {
            "params": collaborative_model.get_params(),
            "training_history": pd.DataFrame(collaborative_model.training_history),
        }
    }


    # -----------------------------Save reports and charts------------------------------------------
    results_df = pd.DataFrame(all_results)
    print_results(results_df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(REPORTS_DIR / "evaluation_results.csv", index=False)
    split_summary.to_csv(REPORTS_DIR / "evaluation_split_summary.csv", index=False)
    collab_training_details["collaborative"]["training_history"].to_csv(
        REPORTS_DIR / "collaborative_training_history.csv", index=False
    )

    plot_results_run()

    print("\nAll reports saved in:", REPORTS_DIR)

    return results_df, split_summary, collab_training_details


if __name__ == "__main__":
    run()
