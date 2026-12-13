
import os
from pathlib import Path

# -----------------------------Project folders------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent
raw_data_dir = project_root / "data" / "raw"
processed_data_dir = project_root / "data" / "processed"
models_dir = project_root / "models"

# -----------------------------Data files-----------------------------------------------------------
# 3 CSV Raw data files
Books = raw_data_dir / "Books.csv"
Users = raw_data_dir / "Users.csv"
Ratings = raw_data_dir / "Ratings.csv"

# 3 CSV Processed data files
Books_clean = processed_data_dir / "books_clean.csv"
Users_clean = processed_data_dir / "users_clean.csv"
Ratings_clean = processed_data_dir / "ratings_clean.csv"

# -----------------------------Models---------------------------------------------------------------
# Default number of recommendations to return
TOP_K=10

# Path to the trained models file
content_based_model = models_dir / "content_based.joblib"
popularity_model = models_dir / "popularity.joblib"
collaborative_model = models_dir / "collaborative.joblib"

# -----------------------------API address----------------------------------------------------------
# Environment variable for the API URL, defaulting to localhost if not set
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# -----------------------------Reports folder-------------------------------------------------------
# path to reports directory
REPORTS_DIR = project_root / "reports"