# Book Recommender

The project will include:

- data loading and cleaning
- popularity-based recommendations
- content-based recommendations
- collaborative filtering
- FastAPI
- Streamlit
- evaluation
- robustness testing
- experiment logging


## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data

This project uses the Book-Crossing dataset (book ratings, book metadata, and user information), as uploaded on Kaggle. The data is not included in this repository, you need to download it first.

- **Source:** https://www.kaggle.com/datasets/ra4u12/bookrecommendation
- **Version:** Version 1 (120.75 MB)
- **License:** GPL 2

### 1. Download the raw data

1. Open the Kaggle link above.
2. Click **Download** and unzip the archive.
3. Put the CSV files into `data/raw/`:
   - `BX-Book-Ratings.csv`
   - `BX-Books.csv`
   - `BX-Users.csv`

Rename the files to : Ratings, Books, Users

### 2. Create the processed data

Install the dependencies and run the data_cleaning script. This writes the cleaned files to `data/processed/`:

Run all commands from the project root (the folder that contains `src/` and `api/`).
```powershell
pip install -r requirements.txt
python -m src.data_cleaning
```

### 3. Train / run the recommender
This trains and saves three models in `models/`:

```powershell
python -m src.train_models
```

Popularity model: number of ratings per book | "What do most readers read?" 
Content-based model: TF-IDF(nemerical features vector) of title, author, publisher | "Which books are similar to this title?" 
The collaborative model: learns one embedding vector (32 numbers) for every user and every book (matrix factorization on implicit feedback). Every rated book is a positive ("read", target 1, weighted by rating / 10) and random books are negatives ("not read", target 0). The match score is `sigmoid(book_bias + user_vector · book_vector)`, between 0 and 1, trained with SGD (stochastic gradient descent). | "Which books will *this user* probably choose?" 

**Make sure the model exists in the `models/` folder before running the server. You can check the contents of the folder with:**
```powershell
Get-ChildItem models
```

### 4. Run the server/fastapi

## Open one terminal and run:

```powershell
uvicorn api.main:app --reload
```

The API is then available at `http://127.0.0.1:8000`.

### Interactive documentation

Open `http://127.0.0.1:8000/docs` for the full, interactive API documentation, where you can also try the endpoints in the browser.

### Endpoints

| Method | Path         | Description                                    |
|--------|--------------|------------------------------------------------|
| GET    | `/`          | Basic information about the API                |
| GET    | `/health`    | Health check (whether the model loaded)        |
| POST   | `/recommend` | Recommendations for a user and/or a title      |

The API chooses the model from the request:

| Request                                                        | Model used              |
|----------------------------------------------------------------|-------------------------|
| `title` found in the catalogue                                 | content-based           |
| known `user_id` (has ratings), no title or title not found     | collaborative filtering |
| unknown `user_id` or no `user_id`, no title or title not found | popularity (cold start) |


### 5. Start Streamlit UI

## Open a second terminal in the project root and run: 

```powershell
python -m streamlit run ui/app.py
```

Streamlit should open a browser page:
http://localhost:8501


### 6. Evaluate the models

Evaluate the models on a per-user train/test split and print Precision@k, Recall@k, Hit Rate@k, MAP, MRR, and NDCG.
The reports are saved as CSV files in `reports/`:

```powershell
python -m src.evaluate_models
```

All three models use the same split. For each user, 20% of the liked titles (rating >= 8) are hidden as the test set.
Popularity and collaborative filtering are trained without these hidden ratings. Content-based recommends from two seed titles of each user.
Collaborative filtering does not use the seed title: it recommends from the user's own training ratings.


### 7. Log evaluation experiments with Weights & Biases (wandb)

Run the evaluation and W&B logging script:

```powershell
python -m src.wandb_logging_run
```

This reruns the evaluation pipeline and creates one W&B run for each model.
Each run logs the evaluation configuration, the metrics at every value in
`K_VALUES` (currently 5, 10, and 20), and the four evaluation reports as tables.
The `collaborative` run also logs its hyperparameters (`model_params` in the run config:
`n_factors`, `n_epochs`, `learning_rate`, `regularization`, `n_negatives`, ...), the training
loss of every epoch (`training_history` table and `training_loss_curve` chart) and `final_train_loss`.

The loss per epoch is also saved in `reports/collaborative_training_history.csv`, and
`python -m src.plot_results` draws it as `reports/charts/collaborative_training_loss.png`.

W&B always runs in `offline` mode: the data is saved only locally under `wandb/`
(one `offline-run-*` folder per model) and nothing is sent to the W&B servers, so no W&B account or login is needed.
