"""Weights & Biases logging for recommender evaluation runs (offline only)."""

import os
import wandb

DEFAULT_PROJECT = "book-recommender"

class ExperimentLogger:
    """
    A wrapper around a single wandb run.
    Runs are always offline: everything is saved locally under ./wandb/ and nothing is
    sent to the W&B servers, so no account or login is needed.
    """

    def __init__(self, name=None, config=None, tags=None, project=DEFAULT_PROJECT):

        # Also override a WANDB_MODE environment variable that may be set on this computer.
        os.environ["WANDB_MODE"] = "offline"

        self.run = wandb.init(
            project=project,
            name=name,
            config=config or {},
            tags=tags or [],
            mode="offline",
            reinit="finish_previous",
        )

    def log(self, metrics, step=None):
        """Log a dictionary of metrics."""
        if step is None:
            self.run.log(metrics)
        else:
            self.run.log(metrics, step=step)

    def finish(self):
        """Close the run."""
        self.run.finish()
