import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import TOP_K

# -----------------------------Content-based recommender--------------------------------------------
class ContentBasedRecommender:
    """Recommend books whose title, author and publisher text is similar."""

    # -----------------------------Initialize-------------------------------------------------------
    def __init__(self):
        self.books = None
        self.vectorizer = None
        self.tfidf_matrix = None
        self.title_keys = None
        self.title_to_index = None


    # -----------------------------Build one text per book------------------------------------------
    @staticmethod
    def build_text(books):
        """
        Combine title (twice), author and publisher into one text per book. Returns a list of strings.
        Static method, because it does not use the recommender object.
        """
        title = books["Book-Title"].fillna("")
        author = books["Book-Author"].fillna("")
        publisher = books["Publisher"].fillna("")
        return (title + " " + title + " " + author + " " + publisher).tolist()


    # -----------------------------Fit: TF-IDF vectors----------------------------------------------
    def fit(self, books):
        """
        Turn string list per book (title + title + author + publisher) into TF-IDF numbers/vectors.
        """
        required = {"ISBN", "Book-Title", "Book-Author", "Publisher"}
        missing = required - set(books.columns)
        if missing:
            raise ValueError(f"Books data is missing columns: {missing}")

        self.books = books.reset_index(drop=True)
        # stop_words="english": removes common English words ("the", "and", "of", ...)
        # min_df=2: ignore words that appear in only one book. 
        self.vectorizer = TfidfVectorizer(stop_words="english", min_df=2)        
        book_texts = self.build_text(self.books)                    # string list per book (title twice + author + publisher)
        self.vectorizer.fit(book_texts)                             # learn vocabulary and IDF values
        self.tfidf_matrix = self.vectorizer.transform(book_texts)   # convert texts to vectors. matrix is stored in sparse form(only non-zero values)
        # The result is a matrix: each row represents a book, each column represents a word, and the value in each cell is the TF-IDF weight of that word in that book.
        
        # create a dictionary title_to_index of books.
        # " ".join(...split()) also turns multiple spaces inside the title into one space.
        self.title_keys = [" ".join(str(t).strip().lower().split()) for t in self.books["Book-Title"]]
        self.title_to_index = {}
        for index, key in enumerate(self.title_keys):
            self.title_to_index.setdefault(key, index)

        return self


    # -----------------------------Find a book by title---------------------------------------------
    def find_book_index(self, title):
        """return the index of the book with the exact title match, otherwise the partial match will be used."""
        if title is None:
            return None
        
        key = " ".join(str(title).strip().lower().split())

        if not key:
            return None

        if self.title_to_index is None:
            raise RuntimeError("The recommender has not been fitted.")

        # A dictionary lookup. Return the exact match.
        if key in self.title_to_index:
            return self.title_to_index[key]

        # The partial match will be used only when the exact match failed.
        for stored_title, index in self.title_to_index.items():
            if key in stored_title:
                return index

        # If no match is found, return None.
        return None


    # -----------------------------Recommend similar books------------------------------------------
    def recommend(self, title, top_k=TOP_K):
        """
        Returns the books most similar to the given title, best first.
        Returns an empty list if the title is not in the catalogue.
        title: the text the user typed. It can be partial, in other capitalization, or with extra spaces,
        so the full cleaned title of the matched book is taken from "query_title".
        """
        if (self.tfidf_matrix is None or self.title_keys is None or self.books is None):
            raise RuntimeError("The recommender has not been fitted. Call fit() before recommend().")
        
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # index of the query book
        index = self.find_book_index(title)
        if index is None:
            return []

        # find the similarity of this book with all other books. with flatten() converts the similarity matrix from 2D to 1D.
        similarity_scores = cosine_similarity(
            self.tfidf_matrix.getrow(index), self.tfidf_matrix,
        ).flatten()
        # Get the book indexes ordered from highest similarity to lowest.
        ranked_indexes = similarity_scores.argsort()[::-1]

        # Get the full cleaned title of the matched query book.
        query_title = self.title_keys[index]   
        seen_titles = {query_title}

        # Go through the books from most to least similar and skip the query book and titles already added.
        results = []
        for i in ranked_indexes:
            # Stop at top_k results, or when the current book has no similarity at all (0)
            if len(results) == top_k or similarity_scores[i] <= 0:
                break

            # Skip titles already used (the query itself, or another edition already added).
            if self.title_keys[i] in seen_titles:
                continue
            
            seen_titles.add(self.title_keys[i])
            book = self.books.iloc[i]
            image_url = book.get("Image-URL-M", "")
            if not isinstance(image_url, str):  # missing values (NaN) become ""
                image_url = ""
            results.append({
                "ISBN": book["ISBN"],
                "Book-Title": book["Book-Title"],
                "Book-Author": book["Book-Author"],
                "Image-URL-M": image_url,
                "similarity": round(float(similarity_scores[i]), 4),
            })
        
        return results


    # -----------------------------Save model-------------------------------------------------------
    def save(self, file_path):
        """Save the fitted recommender to a file."""
        if self.tfidf_matrix is None:
            raise RuntimeError("The recommender has not been fitted. Call fit() before save().")

        joblib.dump(self, file_path)


    # -----------------------------Load model-------------------------------------------------------
    @staticmethod
    def load(path):
        """Load a previously saved recommender object from a file."""
        return joblib.load(path)