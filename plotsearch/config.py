"""File paths and settings used by the other scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indexes"

# raw data (download_data.py)
CMU_DIR = RAW_DIR / "MovieSummaries"
PLOTS_FILE = CMU_DIR / "plot_summaries.txt"
MOVIE_META_FILE = CMU_DIR / "movie.metadata.tsv"
TOT_DIR = RAW_DIR / "trec_tot_2023"

# processed data (prepare_data.py, build_eval_set.py)
MOVIES_FILE = PROCESSED_DIR / "movies.parquet"
PASSAGES_FILE = PROCESSED_DIR / "passages.parquet"
EVAL_FILE = PROCESSED_DIR / "eval_queries.jsonl"

# indexes (build_indexes.py)
BM25_DIR = INDEX_DIR / "bm25"
DENSE_FILE = INDEX_DIR / "dense_passages.npy"

# Ollama runs the LLM and the embedding model. In Docker the address is http://ollama:11434
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = "qwen3.5:4b"
EMBED_MODEL = "qwen3-embedding:0.6b"
