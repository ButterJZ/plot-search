"""Clean the plot summaries and split every plot into overlapping passages.

Run:  python -m plotsearch.prepare_data
Saves movies.parquet (one row per movie) and passages.parquet (one row per passage).
"""
import json
import re

import pandas as pd

from plotsearch import config

PASSAGE_WORDS = 120     # about this many words per passage
OVERLAP_SENTENCES = 2   # neighbouring passages share 2 sentences


def clean_plot(text):
    """Remove leftover Wikipedia markup and fix spacing."""
    text = re.sub(r"\{\{[^}]*\}\}", " ", text)          # templates like {{citation needed}}
    text = text.replace("{{", " ").replace("}}", " ")
    text = text.replace("[[", "").replace("]]", "")
    text = re.sub(r"<[^>]+>", " ", text)               # html tags
    text = re.sub(r"\(\s*[,;]?\s*\)", " ", text)       # empty brackets
    text = re.sub(r"([a-z])\.([A-Z])", r"\1. \2", text)  # "end.It" -> "end. It"
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)        # "word ," -> "word,"
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text):
    """Split after . ! ? when the next word starts with a capital letter or a quote."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z"\'(])', text)
    return [s for s in sentences if s]


def make_passages(sentences):
    """Group sentences into passages of about PASSAGE_WORDS words, with some overlap."""
    passages = []
    start = 0
    while start < len(sentences):
        end = start
        words = 0
        while end < len(sentences) and (words < PASSAGE_WORDS or end == start):
            words += len(sentences[end].split())
            end += 1
        passages.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        start = max(end - OVERLAP_SENTENCES, start + 1)
    return passages


def genre_names(cell):
    """'{"/m/07s9rl0": "Drama"}' -> ['Drama']"""
    if not isinstance(cell, str) or not cell:
        return []
    return list(json.loads(cell).values())


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    plots = pd.read_csv(config.PLOTS_FILE, sep="\t", header=None, names=["wiki_id", "plot"],
                        dtype=str, quoting=3, encoding="utf-8")
    meta = pd.read_csv(config.MOVIE_META_FILE, sep="\t", header=None, dtype=str, encoding="utf-8",
                       names=["wiki_id", "freebase_id", "title", "release_date", "box_office",
                              "runtime", "languages", "countries", "genres"])

    movies = plots.merge(meta[["wiki_id", "title", "release_date", "genres"]], on="wiki_id", how="left")
    movies["title"] = movies["title"].fillna("Wikipedia page " + movies["wiki_id"])  # 99 have no title
    movies["year"] = pd.to_numeric(movies["release_date"].str[:4], errors="coerce").astype("Int64")
    movies["genres"] = movies["genres"].apply(genre_names)
    movies["plot"] = movies["plot"].apply(clean_plot)
    movies = movies[["wiki_id", "title", "year", "genres", "plot"]]
    movies.to_parquet(config.MOVIES_FILE, index=False)
    print(f"movies: {len(movies)}")

    rows = []
    for movie in movies.itertuples():
        for i, text in enumerate(make_passages(split_sentences(movie.plot))):
            rows.append({"wiki_id": movie.wiki_id, "chunk_index": i, "text": text})
    passages = pd.DataFrame(rows)
    passages.to_parquet(config.PASSAGES_FILE, index=False)
    print(f"passages: {len(passages)}")


if __name__ == "__main__":
    main()
