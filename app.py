from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from typing import List

import pandas as pd
import joblib
import requests

from rapidfuzz import process, fuzz

print("Loading models...")

knn = joblib.load("models/knn_model.pkl")

vec_genres = joblib.load("models/vec_genres.pkl")
vec_studios = joblib.load("models/vec_studios.pkl")
vec_type = joblib.load("models/vec_type.pkl")
vec_syn = joblib.load("models/vec_syn.pkl")

scaler = joblib.load("models/scaler.pkl")

final_matrix = joblib.load("models/final_matrix.pkl")

df = joblib.load("models/anime_df.pkl")

print("Models loaded successfully")


app = FastAPI(title="Anime Recommendation API", version="1.0.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------
# GENRE MAP FOR JIKAN API
# -----------------------------
GENRE_MAP = {
    "action": 1,
    "adventure": 2,
    "comedy": 4,
    "drama": 8,
    "fantasy": 10,
    "horror": 14,
    "mystery": 7,
    "romance": 22,
    "sci-fi": 24,
    "slice of life": 36,
    "sports": 30,
    "supernatural": 37,
    "thriller": 41,
}


def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization"""

    import numpy as np
    import math

    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}

    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]

    elif isinstance(obj, np.integer):
        return int(obj)

    elif isinstance(obj, np.floating):
        val = float(obj)

        if math.isnan(val) or math.isinf(val):
            return None

        return val

    elif isinstance(obj, float):

        if math.isnan(obj) or math.isinf(obj):
            return None

        return obj

    elif isinstance(obj, np.ndarray):
        return obj.tolist()

    else:
        return obj


# -----------------------------
# FUZZY TITLE MATCH
# -----------------------------
def find_closest_title(title):

    titles = df["title_english"].fillna("").tolist()

    match = process.extractOne(
        title,
        titles,
        scorer=fuzz.WRatio,
        score_cutoff=70,
    )

    if match:
        return match[0]

    return None


# -----------------------------
# ONLINE TITLE SEARCH
# -----------------------------
def search_anime_online(title, top_n=5):

    url = (
        f"https://api.jikan.moe/v4/anime"
        f"?q={title}&limit={top_n}&order_by=score&sort=desc"
    )

    try:

        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

        results = []

        for anime in data.get("data", []):

            results.append(
                {
                    "mal_id": anime.get("mal_id"),
                    "title": anime.get("title"),
                    "title_english": anime.get("title_english"),
                    "images": anime.get("images", {}),
                    "score": anime.get("score"),
                    "genres": anime.get("genres", []),
                    "synopsis": anime.get("synopsis"),
                    "episodes": anime.get("episodes"),
                    "status": anime.get("status"),
                    "year": anime.get("year"),
                    "type": anime.get("type"),
                }
            )

        return results

    except Exception as e:

        print("Online title search failed:", e)

        return []


# -----------------------------
# ONLINE GENRE SEARCH
# -----------------------------
def search_by_genres_online(genres_input, top_n=10):

    genre_ids = []

    for genre in genres_input:

        genre = genre.lower().strip()

        if genre in GENRE_MAP:
            genre_ids.append(str(GENRE_MAP[genre]))

    if not genre_ids:
        return []

    genres_param = ",".join(genre_ids)

    url = (
        f"https://api.jikan.moe/v4/anime"
        f"?genres={genres_param}"
        f"&order_by=score"
        f"&sort=desc"
        f"&limit={top_n}"
    )

    try:

        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

        results = []

        for anime in data.get("data", []):

            results.append(
                {
                    "mal_id": anime.get("mal_id"),
                    "title": anime.get("title"),
                    "title_english": anime.get("title_english"),
                    "images": anime.get("images", {}),
                    "score": anime.get("score"),
                    "genres": anime.get("genres", []),
                    "synopsis": anime.get("synopsis"),
                    "episodes": anime.get("episodes"),
                    "status": anime.get("status"),
                    "year": anime.get("year"),
                    "type": anime.get("type"),
                }
            )

        return results

    except Exception as e:

        print("Online genre search failed:", e)

        return []


# -----------------------------
# TITLE RECOMMENDATION
# -----------------------------
def get_recommendations(title, top_n=5):

    best_match = find_closest_title(title)

    if not best_match:

        print(f"'{title}' not found locally. Searching online...")

        online_results = search_anime_online(title, top_n)

        return {
            "input": title,
            "matched": None,
            "source": "online",
            "recommendations": online_results,
        }

    idx = df[df["title_english"] == best_match].index[0]

    distances, indices = knn.kneighbors(
        final_matrix[idx],
        n_neighbors=top_n + 20,
    )

    recommendations = []

    for i, dist in zip(indices[0][1:], distances[0][1:]):

        candidate_title = df.iloc[i]["title_english"]

        similarity_to_input = fuzz.WRatio(
            best_match.lower(),
            candidate_title.lower(),
        )

        if similarity_to_input > 75:
            continue

        anime = df.iloc[i]

        recommendations.append(
            {
                "title": anime.get("title_english"),
                "score": (
                    float(anime["score"])
                    if pd.notna(anime["score"])
                    else None
                ),
                "genres": anime.get("genres"),
                "type": anime.get("type"),
                "episodes": anime.get("episodes"),
                "synopsis": (
                    str(anime.get("synopsis"))[:300]
                    if pd.notna(anime.get("synopsis"))
                    else ""
                ),
                "popularity": anime.get("popularity"),
                "members": anime.get("members"),
            }
        )

        if len(recommendations) == top_n:
            break

    return convert_numpy_types(
        {
            "success": True,
            "searched_title": title,
            "matched_title": best_match,
            "recommendations": recommendations,
        }
    )


# -----------------------------
# LOCAL GENRE RECOMMENDATION
# -----------------------------
def genre_recommendation(genres_input, top_n=5, min_score=7.0):

    if isinstance(genres_input, str):
        genres_input = [g.strip() for g in genres_input.split(",")]

    genres_input = [g.lower() for g in genres_input]

    def matches_genres(row_genres):

        if pd.isna(row_genres):
            return False

        row_genres_lower = row_genres.lower()

        return all(g in row_genres_lower for g in genres_input)

    filtered_df = df[df["genres"].apply(matches_genres)].copy()

    is_exact_match = True

    # fallback to ANY genre match
    if filtered_df.empty:

        filtered_df = df[
            df["genres"].apply(
                lambda x: (
                    any(g in str(x).lower() for g in genres_input)
                    if pd.notna(x)
                    else False
                )
            )
        ].copy()

        is_exact_match = False

        if filtered_df.empty:

            return {
                "is_exact_match": False,
                "message": f"No anime found for genres: {genres_input}",
                "recommendations": None,
            }

        print(
            f"Exact match not found. "
            f"Showing partial matches for: {genres_input}"
        )

    filtered_df = filtered_df[filtered_df["score"] >= min_score]

    if filtered_df.empty:

        return {
            "is_exact_match": False,
            "message": (
                f"No anime found with score >= {min_score}. "
                f"Try lowering min_score."
            ),
            "recommendations": None,
        }

    filtered_df = filtered_df.sort_values(
        "score",
        ascending=False,
    )

    results = []

    for _, row in filtered_df.head(top_n).iterrows():

        genres_list = []

        if pd.notna(row["genres"]) and row["genres"]:

            for idx, genre_name in enumerate(
                str(row["genres"]).split(", ")
            ):

                genres_list.append(
                    {
                        "mal_id": idx + 1,
                        "name": genre_name.strip(),
                    }
                )

        results.append(
            {
                "mal_id": row.get("mal_id"),
                "title": row.get("title"),
                "title_english": row.get("title_english"),
                "images": {
                    "jpg": {
                        "large_image_url": row.get("image_url", "")
                    }
                },
                "score": (
                    float(row["score"])
                    if pd.notna(row["score"])
                    else None
                ),
                "genres": genres_list,
                "synopsis": (
                    str(row.get("synopsis", ""))[:500]
                    if pd.notna(row.get("synopsis"))
                    else ""
                ),
                "episodes": (
                    int(row["episodes"])
                    if pd.notna(row["episodes"])
                    else None
                ),
                "status": row.get("status"),
                "year": (
                    int(row["year"])
                    if pd.notna(row["year"])
                    else None
                ),
                "type": row.get("type"),
            }
        )

    return {
        "is_exact_match": is_exact_match,
        "genres_searched": genres_input,
        "total_found": len(filtered_df),
        "recommendations": results,
    }


# -----------------------------
# ROUTES
# -----------------------------
@app.get("/")
def home():

    return {"message": "Anime Recommendation API Running"}


@app.get("/recommend")
def recommend(
    title: str = Query(...),
    top_n: int = Query(5),
):

    result = get_recommendations(title, top_n)

    return result


@app.get("/recommend-by-genre")
def recommend_by_genre(
    genres: List[str] = Query(...),
    top_n: int = Query(10),
    min_score: float = Query(7.0),
):

    genres_str = ",".join(genres)

    result = genre_recommendation(
        genres_str,
        top_n,
        min_score,
    )

    if result.get("recommendations") is None:

        print(
            f"No local results for genres: {genres}. "
            f"Searching online..."
        )

        online_results = search_by_genres_online(
            genres,
            top_n,
        )

        return convert_numpy_types(
            {
                "genres": genres_str,
                "source": "online",
                "recommendations": online_results,
            }
        )

    # RETURN LOCAL RESULTS
    print(result);
    return convert_numpy_types(
        {
            "genres": genres_str,
            "source": (
                "local_exact"
                if result["is_exact_match"]
                else "local_partial"
            ),
            "recommendations": result["recommendations"],
        }
    )



    top_df = df.sort_values(
        by="score",
        ascending=False,
    ).head(limit)

    results = []

    for _, anime in top_df.iterrows():

        results.append(
            {
                "title": anime.get("title_english"),
                "score": (
                    float(anime["score"])
                    if pd.notna(anime["score"])
                    else None
                ),
                "genres": anime.get("genres"),
                "type": anime.get("type"),
            }
        )

    return convert_numpy_types({"results": results})



    query = query.lower()

    matches = df[
        df["title_english"]
        .fillna("")
        .str.lower()
        .str.contains(query)
    ].head(20)

    results = []

    for _, anime in matches.iterrows():

        results.append(
            {
                "title": anime.get("title_english"),
                "score": (
                    float(anime["score"])
                    if pd.notna(anime["score"])
                    else None
                ),
                "genres": anime.get("genres"),
                "type": anime.get("type"),
            }
        )

    return convert_numpy_types({"results": results})