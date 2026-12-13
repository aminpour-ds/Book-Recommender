"""
Run offline W&B evaluation logging from the repository root with:

python -m src.wandb_logging_run
"""

import pandas as pd
from src.wandb_logging import ExperimentLogger
from src.config import Books_clean, Ratings_clean, TOP_K
from src.evaluate_models import K_VALUES, METRICS, RANDOM_STATE, RELEVANT_THRESHOLD, SEEDS_PER_USER, TEST_SIZE
from src.evaluate_models import run as evaluate_all_models


# -----------------------------Dataset and evaluation config----------------------------------------
def dataset_config(ratings, books):
    """Create the dataset and evaluation metadata shared by model runs."""
    return {
        "n_ratings": int(len(ratings)),
        "n_users": int(ratings["User-ID"].nunique()),
        "n_books": int(len(books)),
        "n_unique_rated_books": int(ratings["ISBN"].nunique()),
        "top_k": TOP_K,
        "random_state": RANDOM_STATE,
        "relevance_threshold": RELEVANT_THRESHOLD,
        "test_size": TEST_SIZE,
        "seeds_per_user": SEEDS_PER_USER,
        "k_values": K_VALUES,
    }


# -----------------------------Log one model run----------------------------------------------------
def log_model_run(model_name, results_df, base_config, model_training_details=None):
    """
    Create one W&B run for a model and log its evaluation reports.
    model_training_details: optional {"params": ..., "training_history": ...} for the collaborative filtering model.
    """
    model_results = results_df[results_df["model"] == model_name].copy()

    if model_results.empty:
        print(f"[{model_name}] No evaluation rows found; run skipped.")
        return

    # Hyperparameters (n_factors, learning_rate, ...) are saved in the run config.
    run_config = dict(base_config)
    run_config["model"] = model_name
    if model_training_details is not None:
        run_config["model_params"] = model_training_details["params"]

    # Create a new W&B run object for this model.
    logger = ExperimentLogger(name=model_name, config=run_config,)

    # Two x-axes in one run: evaluation metrics against K, training loss against epoch.
    # The W&B step can only increase, so it cannot be used for both K and epoch.
    logger.define_x_axis("k", [f"{metric}_mean" for metric in METRICS])

    if model_training_details is not None and "training_history" in model_training_details:
        logger.define_x_axis("epoch", ["train_loss"])
        for _, history_row in model_training_details["training_history"].iterrows():
            logger.log({"epoch": int(history_row["epoch"]), "train_loss": float(history_row["train_loss"])})

    for _, result_row in model_results.sort_values("k").iterrows():
        metrics = {"k": int(result_row["k"])}

        for metric in METRICS:
            metrics[f"{metric}_mean"] = float(result_row[f"{metric}_mean"])

        # "k" is logged with the metrics and used as the x-axis.
        logger.log(metrics)

    logger.finish()


# -----------------------------Evaluate and log all models------------------------------------------
def main():
    books = pd.read_csv(Books_clean, dtype={"ISBN": str})
    ratings = pd.read_csv(Ratings_clean, dtype={"ISBN": str})
    base_config = dataset_config(ratings, books)

    # evaluate_all_models() reruns evaluate_models.py and recomputes all reports in memory.
    # It does not read existing CSV files.
    print("Evaluating all models...")
    results_df, split_summary, collab_training_details = evaluate_all_models()

    print("\nAll evaluations finished.")
    print("\nLogging results to W&B...")

    # Log each model's evaluation results in a separate W&B run.
    for model_name in results_df["model"].drop_duplicates().tolist():
        log_model_run(model_name, results_df, base_config, collab_training_details.get(model_name))

    print("\nAll model runs logged to W&B and finished.")
    print("\nW&B runs are offline: the results are saved locally in ./wandb/.")


if __name__ == "__main__":
    main()