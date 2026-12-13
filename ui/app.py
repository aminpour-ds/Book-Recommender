import requests
import streamlit as st
from src.config import API_URL


# -----------------------------UI settings----------------------------------------------------------
# A readable explanation for each model name ("source") that the API returns.
SOURCE_LABELS = {
    "collaborative": "Personalized for you (readers with a taste like yours liked these books)",
    "content-based": "Similar books (content-based: similar title, author and publisher)",
    "popularity": "Popular books (popularity: the most rated books)",
}

# Width of the book-cover images in the UI.
COVER_WIDTH = 70

# Amazon serves a tiny 1x1 pixel instead of a real book cover. 
# Images smaller than 1,000 bytes are treated as invalid.
MIN_COVER_BYTES = 1000

# Amazon may reject requests that do not look like a browser, so a browser User-Agent header
# is added to the http "get" request to Amazon's image server.
COVER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


# -----------------------------Download book cover--------------------------------------------------
# Streamlit decorator tells Streamlit to cache the function's returned data.
@st.cache_data(show_spinner=False, ttl=3600)
def resolve_cover(url):
    """
    Download a book cover from Amazon's image server and return the image bytes.

    url: the book's image link (Image-URL-M).

    requests.get() sends the request directly to Amazon, FastAPI is not involved.
    Returns None if the URL is empty, unreachable, an error, or the tiny "missing" pixel,
    then the UI shows "No cover" instead.
    """
    if not url:
        return None

    try:
        response = requests.get(url, headers=COVER_HEADERS, timeout=4)
    except requests.exceptions.RequestException:
        return None

    if response.status_code != 200:
        return None

    if not response.headers.get("Content-Type", "").startswith("image"):
        return None

    if len(response.content) < MIN_COVER_BYTES:
        return None

    return response.content


# -----------------------------Request recommendations from the API---------------------------------
def get_recommendations(user_id, title, top_k):
    """
    Ask the backend for top_k recommendations. The backend chooses the model from user_id and title. 
    Returns two values when a network error occurs:
    1. None, because no recommendation data was received;
    2. An error message for the UI.
    """
    try:
        response = requests.post(f"{API_URL}/recommend", json={"user_id": user_id.strip() or None,"title": title.strip() or None, "top_k": top_k}, timeout=30,)
    except requests.exceptions.RequestException:
        return None, (f"Could not reach the backend at {API_URL}. Make sure the FastAPI server is running.")

    if response.status_code != 200:
        return None, f"Backend returned an error (status {response.status_code})."

    # response.json() converts the backend's JSON response into a Python dictionary; None means there is no error.
    return response.json(), None    


# -----------------------------Show recommendations-------------------------------------------------
def show_recommendations(data):
    """
    Display the recommendation Books.
    data: contains the recommendation response returned by the FastAPI backend.
    """

    recommendations = data["recommendations"]

    if data.get("message"):
        st.info(data["message"])

    source = data.get("source", "")
    st.subheader(SOURCE_LABELS.get(source, source))

    if not recommendations:
        st.info("No recommendations were returned.")
        return            # Stops the function immediately because there are no books to display.

    # start=1 makes the numbering begin at 1 instead of 0.
    for rank, book in enumerate(recommendations, start=1):
        cover_column, details_column = st.columns([1, 5])       # Creates two Streamlit columns. first column with width ratio 1 and the second column 5.

        with cover_column:
            cover = resolve_cover(book.get("image_url", ""))
            if cover is None:
                st.caption("No cover")
            else:
                st.image(cover, width=COVER_WIDTH)

        with details_column:
            st.markdown(f"**{rank}. {book['title']}**")
            st.write(f"by {book['author']}")
            if book.get("similarity") is not None:
                st.write(f"Similarity: {book['similarity']:.4f}") # :.4f formats it as a decimal number
            # Only the popularity model fills this field, with the book's average rating.
            if book.get("predicted_rating") is not None:
                st.write(f"Average rating: {book['predicted_rating']:.2f}/10")
            if book.get("score") is not None:
                st.write(f"Match score: {book['score']:.0%}")  # 0.83 is shown as 83%
            if book.get("rating_count") is not None:
                st.write(f"Ratings: {book['rating_count']}")

        st.divider()     # Displays a horizontal dividing line after each recommendation for separating the books.


# -----------------------------Page layout----------------------------------------------------------
st.set_page_config(page_title="Book Recommender", layout="centered")

st.title("Book Recommender")
st.write(
    "Enter your **User ID** from your rating history, for collaborative filtering. \n"
    "\n Enter a **book title** for content_based recommendations, or leave both empty for popular books."
)

# Sidebar: settings.
st.sidebar.header("Settings")
top_k = st.sidebar.slider("Number of recommendations", min_value=1, max_value=10, value=5)
with st.form("recommend_form"):
    user_id = st.text_input("User ID (optional)", placeholder="e.g. 276964")
    title = st.text_input("Book title (optional)", placeholder="e.g. The Da Vinci Code")
    submitted = st.form_submit_button("Get recommendations")   # If the user clicks the submitted, it becomes True.

if submitted:
    with st.spinner("Searching for recommendations..."):
        data, error = get_recommendations(
            user_id,
            title,
            top_k,
        )

    if error is not None:
        st.error(error)
    else:
        show_recommendations(data)