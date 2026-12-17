"""Download the raw datasets into data/raw.

Run:  python -m plotsearch.download_data

1. CMU Movie Summary Corpus (Bamman et al., 2013)
   42,306 Wikipedia plot summaries + movie and character metadata.
   https://www.cs.cmu.edu/~ark/personas/
2. TREC Tip-of-the-Tongue 2023 train + dev queries (Arguello et al.)
   300 real "I can't remember this movie" questions, each with the
   Wikipedia page id of the correct movie. Used only for evaluation.
   https://trec-tot.github.io/guidelines-2023
"""
import tarfile
import zipfile

import requests

from plotsearch.config import RAW_DIR, CMU_DIR, TOT_DIR

CMU_URL = "http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz"
TOT_URLS = {
    "train": "https://surfdrive.surf.nl/files/index.php/s/KJFwx32qMT7Tinh/download",
    "dev": "https://surfdrive.surf.nl/files/index.php/s/F1mUvAW06gn7OdP/download",
}


def download(url, out_path):
    """Download a file in chunks (so big files don't have to fit in memory)."""
    if out_path.exists():
        print(f"already downloaded: {out_path.name}")
        return
    print(f"downloading {url}")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    print(f"saved {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. CMU corpus
    tar_path = RAW_DIR / "MovieSummaries.tar.gz"
    download(CMU_URL, tar_path)
    if not CMU_DIR.exists():
        with tarfile.open(tar_path) as tar:
            tar.extractall(RAW_DIR, filter="data")  # filter="data" blocks unsafe paths
        print(f"extracted to {CMU_DIR}")

    # 2. TREC ToT 2023 queries
    TOT_DIR.mkdir(parents=True, exist_ok=True)
    for split, url in TOT_URLS.items():
        zip_path = TOT_DIR / f"{split}.zip"
        download(url, zip_path)
        out_dir = TOT_DIR / split
        if not out_dir.exists():
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(out_dir)
            print(f"extracted to {out_dir}")

    print("done")


if __name__ == "__main__":
    main()
