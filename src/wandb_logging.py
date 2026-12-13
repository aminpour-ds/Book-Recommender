"""
Offline Weights & Biases logging for recommender evaluation runs.
Everything is saved locally under ./wandb/ and nothing is sent to the W&B servers,
so no account or login is needed. Upload later with `wandb sync --sync-all` (optional).
"""

import os
import wandb

DEFAULT_PROJECT = "book-recommender"

# -----------------------------W&B experiment logger------------------------------------------------
class ExperimentLogger:
    """A wrapper around a single wandb run."""

    # -----------------------------Start offline run------------------------------------------------
    def __init__(self, name=None, config=None, project=DEFAULT_PROJECT):

        # override a WANDB_MODE environment variable that may be set on this computer.
        os.environ["WANDB_MODE"] = "offline"

        self.run = wandb.init(
            project=project,
            name=name,
            config=config or {},
            mode="offline",
            reinit="finish_previous",  # finish any currently active W&B run before starting a new one.
        )

    # -----------------------------Set x-axis for metrics-------------------------------------------
    def define_x_axis(self, x_axis, metric_names):
        """Plot each metric in metric_names (e.g. ["recall_mean"]) against x_axis (e.g. "k")."""
        self.run.define_metric(x_axis)
        for metric_name in metric_names:
            self.run.define_metric(metric_name, step_metric=x_axis)

    # -----------------------------Log metrics------------------------------------------------------
    def log(self, metrics, step=None):
        """Log a dictionary of metrics."""
        if step is None:
            self.run.log(metrics)
        else:
            self.run.log(metrics, step=step)

    # -----------------------------Finish run-------------------------------------------------------
    def finish(self):
        """Close the run."""
        self.run.finish()
