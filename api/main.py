from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from src.config import content_based_model, popularity_model, collaborative_model
from src.recommenders.content_based import ContentBasedRecommender
from src.recommenders.popularity import PopularityRecommender
from src.recommenders.collaborative import CollaborativeRecommender


# -----------------------------Load models at startup-----------------------------------------------
# Startup function. FastAPI calls this function once when the server starts.
@asynccontextmanager
async def lifespan(app: FastAPI):
    """it loads the three models once, when the API starts."""
    for model_path in (content_based_model, popularity_model, collaborative_model):
        if not model_path.exists():
            raise RuntimeError(f"Model file not found: {model_path}. Run `python -m src.train_models` in terminal first.")
    app.state.content_model = ContentBasedRecommender.load(content_based_model)
    app.state.popularity_model = PopularityRecommender.load(popularity_model)
    # The collaborative model also knows which users have ratings (users with an embedding),
    # so it is used to decide whether a user is known or a cold-start user.
    app.state.collaborative_model = CollaborativeRecommender.load(collaborative_model)

    yield


# -----------------------------Request schema-------------------------------------------------------
# defines what JSON the client must send to the API when requesting recommendations.
class RecommendationRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True) # setting for cleanup the string_input inside the request model not with strip()
    user_id: str | None = Field(default=None, min_length=1)
    title: str | None = Field(default=None, min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


# -----------------------------Response schema: one book--------------------------------------------
# The shape of one result of a list of recommendations. 
class BookRecommendation(BaseModel):
    ISBN: str
    title: str
    author: str
    similarity: float | None = None
    predicted_rating: float | None = None
    score: float | None = None      # collaborative match score (0-1): how likely the user is to choose this book
    image_url: str = ""
    rating_count: int | None = None


# -----------------------------Response schema------------------------------------------------------
# The shape of the JSON response returned by the API when recommendations are requested.
class RecommendationResponse(BaseModel):
    query: str | None
    user_id: str | None
    cold_start: bool
    source: str     # Possible values for source: content-based | popularity | collaborative
    message: str | None = None
    recommendations: list[BookRecommendation]

# -----------------------------FastAPI app----------------------------------------------------------
# Creating the app on "/docs". The FastAPI app instance/The main entry point for the API.
app = FastAPI(
    title="Book Recommender API",
    description="Book recommendations: popularity, content-based (TF-IDF) and collaborative filtering (matrix factorization).",
    version="1.0.0",
    lifespan=lifespan, # registers the startup function
)


# -----------------------------Endpoint: API information--------------------------------------------
@app.get("/")
def root():
    """Return basic API information."""
    return {
        "message": "Book Recommender API is running.",
        "models": ["content-based", "popularity", "collaborative"],
    }


# -----------------------------Endpoint: health check-----------------------------------------------
@app.get("/health")
def health(request: Request):
    """
    Health check: returns "status": "ok" and "model_loaded": true when all three models are loaded.
    """
    return {
        "status": "ok",
        "model_loaded": (
            hasattr(request.app.state, "content_model")
            and hasattr(request.app.state, "popularity_model")
            and hasattr(request.app.state, "collaborative_model")
        ),
    }


# -----------------------------Convert results to the API response----------------------------------
def build_API_recommendations(recommendations, source):
    """
    Convert recommendation results to the API response shape.
    """
    result = []

    for book in recommendations:
        if source == "popularity":
            recommendation = BookRecommendation(
                ISBN=str(book["ISBN"]),
                title=str(book["Book-Title"]),
                author=str(book["Book-Author"]),
                similarity=None,
                predicted_rating=float(book["average_rating"]),
                image_url=str(book.get("Image-URL-M", "")),
                rating_count=int(book["rating_count"]),
            )
        elif source == "content-based":
            recommendation = BookRecommendation(
                ISBN=str(book["ISBN"]),
                title=str(book["Book-Title"]),
                author=str(book["Book-Author"]),
                similarity=float(book["similarity"]),
                predicted_rating=None,
                image_url=str(book.get("Image-URL-M", "")),
            )
        elif source == "collaborative":
            recommendation = BookRecommendation(
                ISBN=str(book["ISBN"]),
                title=str(book["Book-Title"]),
                author=str(book["Book-Author"]),
                similarity=None,
                predicted_rating=None,
                score=float(book["score"]),
                image_url=str(book.get("Image-URL-M", "")),
            )
        else:
            raise ValueError(f"Unsupported recommendation source: {source}")

        result.append(recommendation)

    return result


# -----------------------------Endpoint: recommendations--------------------------------------------
@app.post("/recommend", response_model=RecommendationResponse)
def recommend(payload: RecommendationRequest, request: Request):
    """
    Choose the model according to the user and title state:
    - title found                       -> content-based (books similar to the title)
    - known user, no title / not found  -> collaborative (personalized for this user)
    - unknown user, no title / not found -> popularity (cold start)
    """
    
    # Gets the model that was loaded at startup.
    content_model = request.app.state.content_model
    popularity_model = request.app.state.popularity_model
    collaborative_model = request.app.state.collaborative_model

    is_known_user = collaborative_model.is_known_user(payload.user_id)
    is_cold_start = not is_known_user
    title_exists = (payload.title is not None and content_model.find_book_index(payload.title) is not None)

    if is_cold_start and not title_exists:
        if payload.title is not None:
            message = f"No book found for '{payload.title}'. Showing popular books instead."
        elif payload.user_id is not None:
            message = f"User '{payload.user_id}' has no ratings yet (cold start). Showing popular books."
        else:
            message = "Cold start: showing popular books."
        return RecommendationResponse(
            query=payload.title,
            user_id=payload.user_id,
            cold_start=True,
            source="popularity",
            message=message,
            recommendations=build_API_recommendations(popularity_model.recommend(top_k=payload.top_k), source="popularity",),
        )

    if is_known_user and not title_exists:
        message = (
            None
            if payload.title is None
            else f"No book found for '{payload.title}'. Showing personalized recommendations instead."
        )
        recommendations = collaborative_model.recommend(user_id=payload.user_id, top_k=payload.top_k)
        return RecommendationResponse(
            query=payload.title,
            user_id=payload.user_id,
            cold_start=False,
            source="collaborative",
            message=message,
            recommendations=build_API_recommendations(recommendations, source="collaborative"),
        )

    # The title exists here, so content-based recommendations are used.
    recommendations = content_model.recommend(title=payload.title, top_k=payload.top_k)
    # create the response object with the original query and the list of recommendations.
    return RecommendationResponse(
        query=payload.title,
        user_id=payload.user_id,
        cold_start=is_cold_start,
        source="content-based",
        message=None,
        recommendations=build_API_recommendations(recommendations, source="content-based",)
    )
