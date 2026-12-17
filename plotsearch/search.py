"""Hybrid search over plot passages: BM25 (keywords) + dense embeddings (meaning).

Both searches return passages. We turn them into a list of movies (a movie is as good
as its best passage) and combine the two movie lists with Reciprocal Rank Fusion.
"""
import bm25s
import numpy as np
import pandas as pd
import requests
import Stemmer

from plotsearch import config

stemmer = Stemmer.Stemmer("english")

# the embedding model works better when the query starts with a short task description
QUERY_INSTRUCTION = ("Instruct: Given a description of a movie that someone half-remembers, "
                     "retrieve plot passages from that movie\nQuery: ")


def embed(texts):
    """Get embedding vectors from the Ollama embedding model."""
    r = requests.post(config.OLLAMA_URL + "/api/embed",
                      json={"model": config.EMBED_MODEL, "input": texts})
    r.raise_for_status()
    return np.array(r.json()["embeddings"], dtype=np.float32)


def load_index():
    """Load the data and both indexes once (the app keeps them in memory)."""
    passages = pd.read_parquet(config.PASSAGES_FILE)
    movies = pd.read_parquet(config.MOVIES_FILE).set_index("wiki_id")
    return {
        "passages": passages,
        "passage_movie": passages["wiki_id"].to_numpy(),  # passage row -> movie id
        "movies": movies,
        "bm25": bm25s.BM25.load(str(config.BM25_DIR)),
        "dense": np.load(config.DENSE_FILE),               # one normalized vector per passage
    }


def passages_to_movies(rows, index, top_k=100):
    """Passage rows (best first) -> list of (movie id, best passage row), best movie first."""
    movies = {}
    for row in rows:
        wiki_id = index["passage_movie"][row]
        if wiki_id not in movies:  # the first passage we see for a movie is its best one
            movies[wiki_id] = int(row)
    return list(movies.items())[:top_k]


def bm25_search(index, query, n=2000):
    tokens = bm25s.tokenize([query], stopwords="en", stemmer=stemmer,
                            return_ids=False, show_progress=False)
    if not tokens[0]:  # the query was only stopwords
        return []
    rows, scores = index["bm25"].retrieve(tokens, k=n, show_progress=False)
    return passages_to_movies(rows[0], index)


def dense_search(index, query, n=2000):
    q = embed([QUERY_INSTRUCTION + query])[0]
    q = q / np.linalg.norm(q)
    scores = index["dense"] @ q.astype(np.float16)  # cosine similarity
    rows = np.argsort(-scores)[:n]
    return passages_to_movies(rows, index)


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: score(movie) = sum of 1 / (k + rank) over the rankings."""
    scores = {}
    best_rows = {}  # movie id -> its best passage from each ranking
    for ranking in rankings:
        for rank, (wiki_id, row) in enumerate(ranking, start=1):
            scores[wiki_id] = scores.get(wiki_id, 0) + 1 / (k + rank)
            best_rows.setdefault(wiki_id, [])
            if row not in best_rows[wiki_id]:
                best_rows[wiki_id].append(row)
    order = sorted(scores, key=scores.get, reverse=True)
    return [(wiki_id, best_rows[wiki_id]) for wiki_id in order]


def search(index, query, top_k=5):
    """Return the top movies with their title, year and best passages."""
    fused = rrf([bm25_search(index, query), dense_search(index, query)])
    results = []
    for wiki_id, rows in fused[:top_k]:
        movie = index["movies"].loc[wiki_id]
        year = movie["year"]
        results.append({
            "wiki_id": wiki_id,
            "title": movie["title"],
            "year": None if pd.isna(year) else int(year),
            "passages": [index["passages"]["text"].iloc[r] for r in rows],
        })
    return results
