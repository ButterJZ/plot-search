"""Build the BM25 index and the dense embedding matrix (skips the ones that already exist).

Run:  python -m plotsearch.build_indexes     (needs Ollama running for the dense part)
"""
import bm25s
import numpy as np
import pandas as pd
from tqdm import tqdm

from plotsearch import config
from plotsearch.search import embed, stemmer


def main():
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    texts = pd.read_parquet(config.PASSAGES_FILE)["text"].tolist()
    print(f"{len(texts)} passages")

    if not config.BM25_DIR.exists():
        print("building bm25 ...")
        bm25 = bm25s.BM25()
        bm25.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer))
        bm25.save(str(config.BM25_DIR))

    if not config.DENSE_FILE.exists():
        print("building dense embeddings (about 30 min on a GPU) ...")
        vectors = []
        for start in tqdm(range(0, len(texts), 64)):
            vectors.append(embed(texts[start:start + 64]))
        matrix = np.vstack(vectors)
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        np.save(config.DENSE_FILE, matrix.astype(np.float16))  # half precision saves memory

    print("indexes ready")


if __name__ == "__main__":
    main()
