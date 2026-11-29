
import os
from pathlib import Path
from typing import Literal, cast

project_root = Path(__file__).resolve().parent.parent
raw_data_dir = project_root / "data" / "raw"
processed_data_dir = project_root / "data" / "processed"
models_dir = project_root / "models"

# 3 CSV Raw data files
Books = raw_data_dir / "Books.csv"
Users = raw_data_dir / "Users.csv"
Ratings = raw_data_dir / "Ratings.csv"

# 3 CSV Processed data files
Books_clean = processed_data_dir / "books_clean.csv"
Users_clean = processed_data_dir / "users_clean.csv"
Ratings_clean = processed_data_dir / "ratings_clean.csv"

# Default number of recommendations to return
TOP_K=10

# Path to the trained models file
content_based_model = models_dir / "content_based.joblib"
popularity_model = models_dir / "popularity.joblib"
collaborative_model = models_dir / "collaborative.joblib"

# Environment variable for the API URL, defaulting to localhost if not set
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# path to reports directory
REPORTS_DIR = project_root / "reports"

# Environment variable for the W&B mode, defaulting to offline if not set
# modes: "online", "offline", "disabled", "shared"
WandbMode = Literal["online", "offline", "disabled", "shared"]

_wanb_mode = os.getenv("WANDB_MODE", "offline").strip().lower()
if _wanb_mode not in {"online", "offline", "disabled", "shared"}:
    raise ValueError(
        f"Invalid WANDB_MODE {_wanb_mode!r}. "
        "Use: online, offline, disabled, or shared."
    )

WANDB_MODE = cast(WandbMode, _wanb_mode)
