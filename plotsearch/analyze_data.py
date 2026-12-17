"""Data analysis for the report: corpus and query statistics + figures.

Run:  python -m plotsearch.analyze_data
Figures are saved to docs/figures/.
"""
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import pandas as pd

from plotsearch import config

FIG_DIR = config.ROOT / "docs" / "figures"


def save(fig, name):
    fig.tight_layout()  # so the axis labels are not cut off
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"saved docs/figures/{name}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    movies = pd.read_parquet(config.MOVIES_FILE)
    passages = pd.read_parquet(config.PASSAGES_FILE)
    with open(config.EVAL_FILE, encoding="utf-8") as f:
        queries = [json.loads(line) for line in f]

    plot_words = movies["plot"].str.split().str.len()
    passages_per_movie = passages.groupby("wiki_id").size()
    query_words = [len((q["title"] + " " + q["text"]).split()) for q in queries]

    print("== corpus")
    print(f"movies: {len(movies)}, passages: {len(passages)}")
    print(f"plot length (words): mean {plot_words.mean():.0f}, median {plot_words.median():.0f}, "
          f"min {plot_words.min()}, max {plot_words.max()}")
    print(f"passages per movie: mean {passages_per_movie.mean():.1f}, max {passages_per_movie.max()}")
    print(f"movies with a year: {movies['year'].notna().sum()} "
          f"(range {movies['year'].min()}-{movies['year'].max()})")
    print(f"movies with at least one genre: {(movies['genres'].str.len() > 0).sum()}")
    print("== evaluation queries")
    print(f"queries: {len(queries)}, words: mean {sum(query_words) / len(query_words):.0f}, "
          f"max {max(query_words)}")

    # 1. plot length
    fig, ax = plt.subplots()
    ax.hist(plot_words.clip(upper=2000), bins=50)
    ax.set_xlabel("words per plot summary (clipped at 2000)")
    ax.set_ylabel("movies")
    ax.set_title("Plot summary length")
    save(fig, "plot_length.png")

    # 2. release year
    fig, ax = plt.subplots()
    years = movies["year"].dropna().astype(int)
    ax.hist(years[(years >= 1900) & (years <= 2016)], bins=range(1900, 2017, 2))
    ax.set_xlabel("release year")
    ax.set_ylabel("movies")
    ax.set_title("Release years (corpus ends in 2012)")
    save(fig, "release_years.png")

    # 3. top genres
    genre_counts = Counter(g for genres in movies["genres"] for g in genres).most_common(15)
    fig, ax = plt.subplots()
    names = [g for g, _ in genre_counts][::-1]
    counts = [c for _, c in genre_counts][::-1]
    ax.barh(names, counts)
    ax.set_xlabel("movies")
    ax.set_title("15 most common genres")
    save(fig, "top_genres.png")

    # 4. query length + answer years
    answer_years = movies.set_index("wiki_id")["year"]
    q_years = [answer_years.get(q["answer_id"]) for q in queries]
    q_years = [int(y) for y in q_years if not pd.isna(y)]
    fig, axes = plt.subplots(1, 2)
    axes[0].hist(query_words, bins=30)
    axes[0].set_xlabel("words per query")
    axes[0].set_ylabel("queries")
    axes[0].set_title("TREC ToT query length")
    axes[1].hist(q_years, bins=range(1920, 2014, 4))
    axes[1].set_xlabel("release year of the answer movie")
    axes[1].set_title("Answer movies by year")
    save(fig, "queries.png")


if __name__ == "__main__":
    main()
