# Anime Recommendation Backend

A FastAPI-based REST API for anime recommendations using machine learning and the Jikan API (MyAnimeList).

## Features

- 🎬 **Title-based Recommendations** - Get similar anime recommendations based on an anime title
- 🏷️ **Genre-based Recommendations** - Search anime by multiple genres
- ⭐ **Top Anime** - Fetch the highest-rated anime
- 🔍 **Search** - Search anime by title/keywords
- 🌐 **Fallback to Online** - Automatically searches MAL via Jikan API if local data not found
- 🚫 **Smart Filtering** - Prevents recommending sequels/seasons of the same anime

## Tech Stack

- **Framework:** FastAPI
- **Server:** Uvicorn
- **Data Processing:** Pandas
- **ML:** Scikit-learn (KNN, TF-IDF, MinMaxScaler)
- **Fuzzy Matching:** RapidFuzz
- **API Fallback:** Requests + Jikan API
- **Model Persistence:** Joblib

## Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

1. **Clone the repository**
```bash
git clone <repo-url>
cd AnimeRecommendationBackend
```

2. **Create virtual environment** (optional but recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Place model files**
Create a `models/` folder in the root directory and place the following pickle files:
- `knn_model.pkl` - KNN model for recommendations
- `final_matrix.pkl` - Feature matrix
- `vec_genres.pkl` - Genre vectorizer
- `vec_studios.pkl` - Studio vectorizer
- `vec_type.pkl` - Type vectorizer
- `vec_syn.pkl` - Synopsis vectorizer
- `scaler.pkl` - MinMaxScaler
- `anime_df.pkl` - Anime dataset (DataFrame)

## Running Locally

```bash
uvicorn app:app --reload
```

Server will start at `http://127.0.0.1:8000`

**API Documentation:**
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## API Endpoints

### 1. Home
```
GET /
```
Returns API status.

**Response:**
```json
{
  "message": "Anime Recommendation API Running"
}
```

---

### 2. Recommend by Title
```
GET /recommend?title=one%20piece&top_n=5
```

Find similar anime recommendations based on an anime title.

**Query Parameters:**
- `title` (required): Anime title to search for
- `top_n` (optional): Number of recommendations (default: 5)

**Response:**
```json
{
  "success": true,
  "searched_title": "one piece",
  "matched_title": "One Piece",
  "recommendations": [
    {
      "mal_id": 123,
      "title": "Anime Title",
      "title_english": "English Title",
      "images": {
        "jpg": {
          "large_image_url": "https://..."
        }
      },
      "score": 8.5,
      "genres": [
        { "mal_id": 1, "name": "Action" },
        { "mal_id": 2, "name": "Adventure" }
      ],
      "synopsis": "...",
      "episodes": 12,
      "status": "Finished Airing",
      "year": 2024,
      "type": "TV"
    }
  ]
}
```

---

### 3. Recommend by Genre
```
GET /recommend-by-genre?genres=Fantasy&genres=Sports&top_n=10&min_score=7
POST /recommend-by-genre?genres=Fantasy&genres=Sports&top_n=10&min_score=7
```

Find anime recommendations by one or multiple genres.

**Query Parameters:**
- `genres` (required): Genre(s) to filter by (can pass multiple)
- `top_n` (optional): Number of recommendations (default: 10)
- `min_score` (optional): Minimum MAL score (default: 7.0)

**Response:**
```json
{
  "genres": "Fantasy,Sports",
  "source": "local",
  "recommendations": [
    {
      "mal_id": 456,
      "title": "Anime Title",
      "title_english": "English Title",
      "images": {...},
      "score": 9.2,
      "genres": [{"mal_id": 1, "name": "Fantasy"}],
      "synopsis": "...",
      "episodes": 24,
      "status": "Finished Airing",
      "year": 2023,
      "type": "TV"
    }
  ]
}
```

---

### 4. Top Anime
```
GET /top?limit=10
```

Get the highest-rated anime.

**Query Parameters:**
- `limit` (optional): Number of results (default: 10)

**Response:**
```json
{
  "results": [...]
}
```

---

### 5. Search Anime
```
GET /search?query=naruto
```

Search anime by title/keywords.

**Query Parameters:**
- `query` (required): Search keyword
- Returns up to 20 results

**Response:**
```json
{
  "results": [...]
}
```

---

## Response Format

All anime objects follow this TypeScript type:

```typescript
type Anime = {
  mal_id: number;
  title: string;
  title_english?: string;
  images: { jpg: { large_image_url: string } };
  score: number;
  genres: { mal_id: number; name: string }[];
  synopsis: string;
  episodes: number;
  status: string;
  year: number;
  type: string;
};
```

## Error Handling

The API includes comprehensive error handling:

- **404 Anime Not Found:** Returns online search results from Jikan API
- **NaN/Infinity Values:** Automatically converted to `null` for JSON serialization
- **Invalid Genres:** Falls back to partial genre matching or online search
- **API Timeouts:** Gracefully handles Jikan API failures

## Key Features

### Smart Anime Filtering
- Prevents recommending sequels/seasons of the searched anime
- Uses fuzzy string matching (WRatio > 75% similarity filter)

### Fallback System
- If anime not found locally → searches MyAnimeList via Jikan API
- If exact genre match not found → searches online or shows partial matches

### Type Conversion
- Automatically converts NumPy data types to JSON-compatible Python types
- Handles NaN and infinity values

## Project Structure

```
AnimeRecommendationBackend/
├── app.py                 # Main FastAPI application
├── requirements.txt       # Python dependencies
├── vercel.json           # Vercel deployment config
├── README.md             # This file
└── models/               # ML models (pickle files)
    ├── knn_model.pkl
    ├── final_matrix.pkl
    ├── anime_df.pkl
    └── ...
```

## Deployment

### Deploy to Vercel

1. Create `vercel.json`:
```json
{
  "builds": [{"src": "app.py", "use": "@vercel/python"}],
  "routes": [{"src": "/(.*)", "dest": "app.py"}]
}
```

2. Push to GitHub and connect to Vercel

3. For large model files, consider:
   - AWS S3 storage
   - Hugging Face Hub
   - Cloud Blob storage

### Deploy to Other Platforms
- Heroku
- Railway
- Render
- AWS Lambda
- Google Cloud Run

## CORS

CORS is enabled for all origins, methods, and headers to support any frontend client.

## Example Requests

### cURL

```bash
# Recommend by title
curl "http://localhost:8000/recommend?title=one%20piece&top_n=5"

# Recommend by genre (multiple)
curl "http://localhost:8000/recommend-by-genre?genres=Fantasy&genres=Sports&top_n=10"

# Top anime
curl "http://localhost:8000/top?limit=10"

# Search
curl "http://localhost:8000/search?query=naruto"
```

### JavaScript/Fetch

```javascript
// Recommend by genre
const response = await fetch(
  'http://localhost:8000/recommend-by-genre?genres=Fantasy&genres=Sports&top_n=10'
);
const data = await response.json();
console.log(data.recommendations);
```

## Performance Notes

- **KNN Search:** O(n*d) where n = dataset size, d = features
- **Fuzzy Matching:** Fast string similarity with RapidFuzz
- **Caching:** Models are loaded once on startup

## Contributing

Feel free to submit issues and enhancement requests!

## License

MIT License

## Support

For issues, questions, or suggestions, please create an issue in the repository.
