import streamlit as st
import pandas as pd
import ast
import re
import numpy as np
import html
from textwrap import dedent
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Movie Discovery Assistant",
    page_icon="🎬",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown(
    """
<style>
.stApp {
    background: linear-gradient(135deg, #0f172a, #111827, #1e1b4b);
    color: white;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.title {
    text-align: center;
    font-size: 64px;
    font-weight: 800;
    background: linear-gradient(to right, #ff416c, #ff4b2b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #d1d5db;
    margin-bottom: 35px;
}

.section-title {
    font-size: 34px;
    font-weight: bold;
    color: white;
    margin-top: 20px;
    margin-bottom: 18px;
}

.stTextInput input {
    background-color: rgba(255,255,255,0.95);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 15px;
    color: black !important;
    padding: 14px;
    font-size: 18px;
}

.stTextInput input::placeholder {
    color: #555555;
}

.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] {
    background-color: rgba(255,255,255,0.08);
    border-radius: 15px;
}

.stTextInput label,
.stSelectbox label,
.stMultiSelect label {
    color: white !important;
    font-size: 18px;
    font-weight: 600;
}

.stButton > button {
    background: linear-gradient(to right, #ff416c, #ff4b2b);
    color: white;
    border: none;
    border-radius: 15px;
    height: 3.3em;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
    box-shadow: 0px 4px 15px rgba(255,75,43,0.35);
}

.stButton > button:hover {
    transform: translateY(-2px) scale(1.02);
    box-shadow: 0px 6px 20px rgba(255,75,43,0.55);
}

.card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 22px;
    border-radius: 22px;
    margin-bottom: 18px;
    transition: 0.3s ease;
    box-shadow: 0px 4px 20px rgba(0,0,0,0.25);
}

.card:hover {
    transform: translateY(-4px);
    background: rgba(255,255,255,0.10);
    box-shadow: 0px 8px 25px rgba(0,0,0,0.35);
}

.movie-title {
    font-size: 22px;
    font-weight: bold;
    color: white;
    margin-bottom: 8px;
}

.small-text {
    color: #d1d5db;
    font-size: 14px;
    line-height: 1.6;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent;
    color: #d1d5db;
    font-size: 18px;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #ff4b2b !important;
}

section[data-testid="stSidebar"] {
    background: rgba(17,24,39,0.95);
}
</style>
""",
    unsafe_allow_html=True
)

# ---------------- HELPERS ----------------
def convert(text):
    if isinstance(text, list):
        return text
    return [i["name"] for i in ast.literal_eval(text)]

def fetch_director(text):
    return [i["name"] for i in ast.literal_eval(text) if i["job"] == "Director"]

def convert10(text):
    L = []
    counter = 0
    for i in ast.literal_eval(text):
        if counter != 10:
            L.append(i["name"])
            counter += 1
        else:
            break
    return L

def join_list(x):
    if isinstance(x, list):
        return " ".join(x)
    return str(x)

def normalize_text(text):
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())

def build_weighted_text(row):
    title = str(row["title"]).lower()
    overview = join_list(row["overview"]).lower()
    genres = join_list(row["genres"]).lower()
    keywords = join_list(row["keywords"]).lower()
    cast = join_list(row["cast"]).lower()
    crew = join_list(row["crew"]).lower()

    return " ".join([
        title,
        overview, overview, overview,
        genres, genres,
        keywords, keywords,
        cast,
        crew
    ])

def render_card(title, lines=None):
    if lines is None:
        lines = []

    safe_title = html.escape(str(title))
    safe_lines = "".join(
        f"<div class='small-text'>{html.escape(str(line))}</div>"
        for line in lines
        if str(line).strip()
    )

    st.markdown(
        dedent(f"""
        <div class="card">
            <div class="movie-title">🎞 {safe_title}</div>
            {safe_lines}
        </div>
        """),
        unsafe_allow_html=True
    )

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    movies = pd.read_csv(
        "data/movies.csv",
        engine="python",
        on_bad_lines="skip",
        encoding="utf-8-sig",
        skipinitialspace=True
    )

    credits = pd.read_csv(
        "data/credits.csv",
        engine="python",
        on_bad_lines="skip",
        encoding="utf-8-sig",
        skipinitialspace=True
    )

    movies.columns = movies.columns.str.strip()
    credits.columns = credits.columns.str.strip()

    movies = movies.merge(credits, on="title")
    movies = movies[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]].copy()

    movies["genres"] = movies["genres"].apply(convert)
    movies["keywords"] = movies["keywords"].apply(convert)
    movies["cast"] = movies["cast"].apply(convert10)
    movies["crew"] = movies["crew"].apply(fetch_director)

    movies.dropna(inplace=True)
    movies["overview"] = movies["overview"].apply(lambda x: x.split())

    def create_tags(row):
        tags = []
        tags += row["overview"] * 3
        tags += row["genres"] * 2
        tags += row["keywords"] * 2
        tags += row["cast"]
        tags += row["crew"]
        return tags

    movies["tags"] = movies.apply(create_tags, axis=1)

    new_df = movies[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew", "tags"]].copy()
    new_df["search_text"] = new_df.apply(build_weighted_text, axis=1)

    new_df["title_norm"] = new_df["title"].apply(normalize_text)
    new_df["genres_norm"] = new_df["genres"].apply(lambda x: normalize_text(join_list(x)))
    new_df["keywords_norm"] = new_df["keywords"].apply(lambda x: normalize_text(join_list(x)))
    new_df["cast_norm"] = new_df["cast"].apply(lambda x: normalize_text(join_list(x)))
    new_df["crew_norm"] = new_df["crew"].apply(lambda x: normalize_text(join_list(x)))

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = tfidf.fit_transform(new_df["search_text"])

    return new_df, tfidf, vectors

movies, tfidf, vectors = load_model()

# ---------------- SEARCH ----------------
def search_movies(query, field="All", top_n=8):
    q = query.strip()
    if not q:
        return pd.DataFrame(columns=["movie_id", "title", "score"])

    q_norm = normalize_text(q)

    if field == "Title":
        mask = movies["title_norm"].str.contains(q_norm, na=False)
    elif field == "Cast":
        mask = movies["cast_norm"].str.contains(q_norm, na=False)
    elif field == "Crew":
        mask = movies["crew_norm"].str.contains(q_norm, na=False)
    elif field == "Genre":
        mask = movies["genres_norm"].str.contains(q_norm, na=False)
    elif field == "Keywords":
        mask = movies["keywords_norm"].str.contains(q_norm, na=False)
    else:
        mask = (
            movies["title_norm"].str.contains(q_norm, na=False) |
            movies["cast_norm"].str.contains(q_norm, na=False) |
            movies["crew_norm"].str.contains(q_norm, na=False) |
            movies["genres_norm"].str.contains(q_norm, na=False) |
            movies["keywords_norm"].str.contains(q_norm, na=False)
        )

    results = movies[mask].copy()

    if not results.empty:
        results["score"] = 1.0
        return results[["movie_id", "title", "score"]].head(top_n)

    query_vec = tfidf.transform([q.lower()])
    scores = linear_kernel(query_vec, vectors).flatten()

    top_indices = scores.argsort()[::-1]
    results = movies.iloc[top_indices][["movie_id", "title"]].copy()
    results["score"] = scores[top_indices]
    results = results[results["score"] > 0]

    return results.head(top_n)

# ---------------- RECOMMEND ----------------
def recommend(movie, top_n=5):
    index = movies[movies["title"] == movie].index[0]
    scores = linear_kernel(vectors[index], vectors).flatten()
    movie_indices = scores.argsort()[::-1][1:top_n + 1]
    return [(movies.iloc[i].title, float(scores[i])) for i in movie_indices]

# ---------------- MOOD MATCHER ----------------
MOOD_MAP = {
    "Feel-good": "happy cheerful family comedy uplifting",
    "Thriller": "thriller suspense mystery dark intense",
    "Romantic": "romance love emotional relationship",
    "Action": "action adventure heroic explosive",
    "Thought-provoking": "psychological science fiction deep",
    "Chill": "relaxing calm peaceful easy watching"
}

VIBE_MAP = {
    "Any": "",
    "Fast-paced": "fast energetic",
    "Emotional": "emotional heartfelt",
    "Mind-bending": "mind bending mysterious",
    "Family-friendly": "family lighthearted",
    "Dark": "dark intense suspense"
}

genre_pool = sorted({g for lst in movies["genres"] for g in lst})

# ---------------- SIDEBAR ----------------
st.sidebar.title("How to use")
st.sidebar.info(
    "Search by movie title, actor, director, genre, or keyword.\n\n"
    "Examples:\n"
    "- Tom Holland\n"
    "- Nolan\n"
    "- action\n"
    "- romance\n"
    "- space"
)

# ---------------- HEADER ----------------
st.markdown("<div class='title'>🎬 Movie Discovery Assistant</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Search by title, actor, director, genre, keyword, or get a movie based on your mood 🍿</div>",
    unsafe_allow_html=True
)

tabs = st.tabs(["🔎 Search", "🎥 Similar Movies", "✨ Pick for Me"])

# ---------------- TAB 1: SEARCH ----------------
with tabs[0]:
    st.markdown("<div class='section-title'>Search Movies</div>", unsafe_allow_html=True)
    st.caption("Search by title, actor, director, genre, or keywords.")

    col1, col2 = st.columns([3, 1])

    with col1:
        query = st.text_input(
            "Search",
            placeholder="Example: Tom Holland, Nolan, action, romance..."
        )

    with col2:
        field = st.selectbox(
            "Search In",
            ["All", "Title", "Cast", "Crew", "Genre", "Keywords"]
        )

    if st.button("🔎 Search"):
        results = search_movies(query, field)

        if results.empty:
            st.warning("No matching movies found.")
        else:
            st.markdown("<div class='section-title'>Results</div>", unsafe_allow_html=True)

            cols = st.columns(2)
            for idx, (_, row) in enumerate(results.iterrows()):
                with cols[idx % 2]:
                    render_card(row["title"], [f"Match Score: {row['score']:.3f}"])

# ---------------- TAB 2: SIMILAR MOVIES ----------------
with tabs[1]:
    st.markdown("<div class='section-title'>Find Similar Movies</div>", unsafe_allow_html=True)

    selected_movie = st.selectbox("Choose a movie", movies["title"].values)

    if st.button("🎬 Recommend Movies"):
        recs = recommend(selected_movie)

        st.markdown("<div class='section-title'>Recommended Movies</div>", unsafe_allow_html=True)

        cols = st.columns(5)
        for i, (movie, score) in enumerate(recs):
            with cols[i]:
                render_card(movie, [f"Similarity: {score:.3f}"])

# ---------------- TAB 3: PICK FOR ME ----------------
with tabs[2]:
    st.markdown("<div class='section-title'>Movie Mood Matcher</div>", unsafe_allow_html=True)
    st.caption("Choose a mood and vibe to discover movies.")

    col1, col2 = st.columns(2)

    with col1:
        mood = st.selectbox("Mood", list(MOOD_MAP.keys()))
        vibe = st.selectbox("Vibe", list(VIBE_MAP.keys()))

    with col2:
        genre_choice = st.multiselect("Preferred Genres", genre_pool[:40])

    if st.button("✨ Find My Movie"):
        query_parts = [
            MOOD_MAP[mood],
            VIBE_MAP[vibe],
            " ".join(genre_choice)
        ]

        mood_query = " ".join([part for part in query_parts if part.strip()])
        results = search_movies(mood_query, field="All", top_n=6)

        if results.empty:
            st.warning("No good match found.")
        else:
            best_pick = results.iloc[0]
            st.success(f"🎬 Best Pick For You: {best_pick['title']}")

            st.markdown("<div class='section-title'>Suggested Movies</div>", unsafe_allow_html=True)

            cols = st.columns(2)
            for idx, (_, row) in enumerate(results.iterrows()):
                with cols[idx % 2]:
                    render_card(
                        row["title"],
                        [
                            f"Match Score: {row['score']:.3f}",
                            f"Mood: {mood}",
                            f"Vibe: {vibe}"
                        ]
                    )