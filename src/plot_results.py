"""
Draw charts from the CSV files that evaluate_models.py saves in the reports folder.

evaluate_models.py calls run() automatically at the end. To redraw the charts
from the existing CSV files without rerunning the evaluation:
    python -m src.plot_results
"""

import matplotlib.pyplot as plt
import pandas as pd
from src.config import REPORTS_DIR

# -----------------------------Chart settings-------------------------------------------------------
CHARTS_DIR = REPORTS_DIR / "charts"
MODEL_COLORS = {
    "content_based": "tab:blue",
    "popularity": "tab:orange",
    "collaborative": "tab:green",
}


# -----------------------------Bar chart: all metrics at one K--------------------------------------
def plot_metrics_at_k(results, k=10):
    """Bar chart: every metric at one K, one bar per model."""
    metrics = ["precision", "recall", "hit_rate", "mrr"]
    data = results[results["k"] == k].set_index("model")
    data = data[[f"{metric}_mean" for metric in metrics]]
    data.columns = metrics

    colors = [MODEL_COLORS[model] for model in data.index]
    ax = data.T.plot(kind="bar", figsize=(9, 5), rot=0, color=colors)
    ax.set_title(f"Model comparison at K={k}")
    ax.set_ylabel("score (higher is better)")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / f"metrics_at_{k}.png")
    plt.close()


# -----------------------------Line chart: one metric by K------------------------------------------
def plot_metric_by_k(results, metric):
    """Line chart: how one metric changes when K grows, one line per model."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for model, model_df in results.groupby("model"):
        ax.plot(
            model_df["k"],
            model_df[f"{metric}_mean"],
            marker="o",
            label=model,
            color=MODEL_COLORS[model],
        )

    ax.set_title(f"{metric} by K")
    ax.set_xlabel("K (number of recommendations)")
    ax.set_ylabel(metric)
    ax.set_xticks(sorted(results["k"].unique()))
    ax.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / f"{metric}_by_k.png")
    plt.close()


# -----------------------------Line chart: training loss--------------------------------------------
def plot_training_loss(history):
    """Line chart: collaborative filtering training loss per epoch (should go down)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["epoch"], history["train_loss"], marker="o")
    ax.set_title("Collaborative filtering: training loss per epoch")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (lower is better)")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "collaborative_training_loss.png")
    plt.close()


# -----------------------------Draw all charts------------------------------------------------------
def run():
    results = pd.read_csv(REPORTS_DIR / "evaluation_results.csv")
    history_file = REPORTS_DIR / "collaborative_training_history.csv"

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_metrics_at_k(results, k=10)
    plot_metric_by_k(results, "hit_rate")
    if history_file.exists():
        plot_training_loss(pd.read_csv(history_file))

    print("Charts saved in:", CHARTS_DIR)


if __name__ == "__main__":
    run()
