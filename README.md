# Book Recommender

A book recommendation system built on the Book-Crossing dataset. The project includes:

- data loading and cleaning
- popularity-based recommendations
- content-based recommendations (TF-IDF)
- collaborative filtering (matrix factorization)
- FastAPI backend
- Streamlit UI
- offline evaluation (ranx) and result charts
- experiment logging with Weights & Biases (offline)
- Docker image and Kubernetes job for running on a cluster


## Setup

Use Python 3.14 (the same version as the Docker image). `requirements.txt` pins exact library
versions, so your PC and the cluster install the same libraries.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run all commands from the project root (the folder that contains `src/`, `api/` and `ui/`).

## Data

This project uses the Book-Crossing dataset (book ratings, book metadata, and user information), as uploaded on Kaggle. The data is not included in this repository, so it needs to be downloaded first.

- **Source:** https://www.kaggle.com/datasets/ra4u12/bookrecommendation
- **Version:** Version 1 (120.75 MB)
- **License:** GPL 2

### 1. Download the raw data

1. Open the Kaggle link above.
2. Click **Download** and unzip the archive.
3. Put the CSV files into `data/raw/` and rename them:

   | Kaggle file           | Rename to     |
   |-----------------------|---------------|
   | `BX-Book-Ratings.csv` | `Ratings.csv` |
   | `BX-Books.csv`        | `Books.csv`   |
   | `BX-Users.csv`        | `Users.csv`   |

### 2. Create the processed data

Run the data cleaning script. It writes the cleaned files to `data/processed/`
(`books_clean.csv`, `users_clean.csv`, `ratings_clean.csv`):

```powershell
python -m src.data_cleaning
```

Users and books with fewer than 5 ratings are removed, to reduce sparsity for collaborative filtering.

### 3. Train the models

This trains and saves three models in `models/`:

```powershell
python -m src.train_models
```

| Model | How it works | Question it answers |
|-------|--------------|---------------------|
| Popularity | Number of ratings per book (ties: higher average rating first) | "What do most readers read?" |
| Content-based | TF-IDF vectors of title, author and publisher, cosine similarity | "Which books are similar to this title?" |
| Collaborative | Learns one embedding vector (32 numbers) for every user and every book (matrix factorization on implicit feedback). Every rated book is a positive ("read", target 1, weighted by rating / 10) and random books are negatives ("not read", target 0). The match score is `sigmoid(book_bias + user_vector · book_vector)`, between 0 and 1, trained with SGD (stochastic gradient descent). | "Which books will *this user* probably choose?" |

**Make sure the models exist in the `models/` folder before running the server:**

```powershell
Get-ChildItem models
```

Steps 2 and 3 only need to run once. Run them again only when the raw data, the cleaning rules
or the model code change. After that, start the API and the Streamlit UI (steps 4 and 5).
The API only loads the files in `models/`; it does not read `data/processed/`.

### 4. Run the FastAPI server

Open one terminal and run:

```powershell
uvicorn api.main:app --reload
```

The API is then available at `http://127.0.0.1:8000`.
Open `http://127.0.0.1:8000/docs` for the interactive API documentation, where you can also try the endpoints in the browser.

#### Endpoints

| Method | Path         | Description                                    |
|--------|--------------|------------------------------------------------|
| GET    | `/`          | Basic information about the API                |
| GET    | `/health`    | Health check (whether the models are loaded)   |
| POST   | `/recommend` | Recommendations for a user and/or a title      |

Request body of `/recommend` (all fields optional):

```json
{"user_id": "276964", "title": "The Da Vinci Code", "top_k": 5}
```

`top_k` must be between 1 and 50 (default 5). The API chooses the model from the request:

| Request                                                        | Model used              |
|----------------------------------------------------------------|-------------------------|
| `title` found in the catalogue                                 | content-based           |
| known `user_id` (has ratings), no title or title not found     | collaborative filtering |
| unknown `user_id` or no `user_id`, no title or title not found | popularity (cold start) |

Each recommendation contains `ISBN`, `title`, `author` and `image_url`, plus the score of the model used:
`similarity` (content-based), `score` (collaborative match score, 0-1) or
`predicted_rating` (the average rating) and `rating_count` (popularity).

### 5. Start the Streamlit UI

With the API running, open a second terminal in the project root and run:

```powershell
python -m streamlit run ui/app.py
```

Streamlit opens a browser page at http://localhost:8501.
The UI calls the API at `http://127.0.0.1:8000` by default; set the `API_URL` environment variable to use another address.

### 6. Evaluate the models

Evaluate the three models on a per-user train/test split:

```powershell
python -m src.evaluate_models
```

The evaluation needs the processed data (step 2), but not the saved models: it trains its own models on the training part of the split.
It uses 1,000 random users who have at least 4 liked titles (rating >= 8).
All three models use the same split. For each user, 20% of the liked titles are hidden as the test set.
Popularity and collaborative filtering are trained without these hidden ratings. Content-based recommends from two seed titles of each user.
Collaborative filtering does not use the seed title: it recommends from the user's own training ratings.

The script prints Precision@K, Recall@K, F1@K, Hit Rate@K and MRR@K for K = 5, 10 and 20, and saves to `reports/`:

| File | Content |
|------|---------|
| `evaluation_results.csv` | mean of every metric per model and K |
| `evaluation_split_summary.csv` | train/test split and seed titles per user |
| `collaborative_training_history.csv` | collaborative filtering training loss per epoch |
| `charts/metrics_at_10.png` | all models compared at K=10 |
| `charts/hit_rate_by_k.png` | hit rate per model for every K |
| `charts/collaborative_training_loss.png` | training loss per epoch |

The charts are drawn automatically at the end of the evaluation. To redraw them from the existing CSV files:

```powershell
python -m src.plot_results
```

### 7. Log evaluation experiments with Weights & Biases (offline)

Run the evaluation and offline W&B logging script:

```powershell
python -m src.wandb_logging_run
```

This reruns the evaluation (including the reports and charts above) and creates one W&B run per model.
Each run logs the evaluation configuration and the mean metrics for each K, with K on the x-axis.
The collaborative run also logs its hyperparameters (`model_params` in the run config) and the
training loss per epoch (`train_loss`, with epoch on the x-axis).

W&B runs in offline mode: run data is saved locally under `wandb/`, in a separate
`offline-run-*` folder for each model. Nothing is uploaded, and no W&B account
or login is needed to run the script.

#### Optional: view the runs on wandb.ai

To see the charts in the W&B web UI, log in once with your API key (from https://wandb.ai/authorize)
and upload the offline runs:

```powershell
wandb login
wandb sync --sync-all
```

The runs appear in the `book-recommender` project.

### 8. Run on the cluster (Docker + Kubernetes)

The Docker image runs the full pipeline: data cleaning, training, then evaluation with W&B logging.

```powershell
docker build -t miam769240/book-recommender:latest .
docker push miam769240/book-recommender:latest
kubectl apply -f k8s/train-job.yml
```

The Kubernetes job (`k8s/train-job.yml`) mounts `data/`, `models/`, `reports/` and `wandb/` from the
`dsw-pvc` volume (folder `book-recommender/`). Put the raw CSV files in `book-recommender/data/raw/`
on the volume before starting the job. Follow and clean up the job with:

```powershell
kubectl logs -f job/book-recommender-train
kubectl delete job book-recommender-train
```
