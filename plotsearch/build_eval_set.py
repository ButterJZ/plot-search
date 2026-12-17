"""Build the evaluation set: TREC ToT 2023 queries whose answer movie is in the CMU corpus.

Run:  python -m plotsearch.build_eval_set

Both datasets identify a movie by its Wikipedia page id, so we can match them directly.
"""
import json

from plotsearch.config import PLOTS_FILE, TOT_DIR, EVAL_FILE, PROCESSED_DIR


def load_plot_ids():
    """Return the set of Wikipedia ids that have a plot summary."""
    ids = set()
    with open(PLOTS_FILE, encoding="utf-8") as f:
        for line in f:
            wiki_id = line.split("\t", 1)[0]
            ids.add(wiki_id)
    return ids


def main():
    plot_ids = load_plot_ids()
    print(f"movies with a plot summary: {len(plot_ids)}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(EVAL_FILE, "w", encoding="utf-8") as out:
        for split in ["train", "dev"]:
            # the zip files contain an extra folder with the same name (train/train/...)
            path = TOT_DIR / split / split / "queries.jsonl"
            total = 0
            matched = 0
            with open(path, encoding="utf-8") as f:
                for line in f:
                    q = json.loads(line)
                    total += 1
                    if q["wikipedia_id"] in plot_ids:
                        matched += 1
                        row = {
                            "query_id": q["id"],
                            "split": split,
                            "title": q["title"],      # the forum post title
                            "text": q["text"],        # the full description
                            "answer_id": q["wikipedia_id"],
                            "answer_url": q["wikipedia_url"],
                        }
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{split}: {matched} of {total} queries have their answer in the corpus")
            kept += matched

    print(f"saved {kept} evaluation queries to {EVAL_FILE}")


if __name__ == "__main__":
    main()
