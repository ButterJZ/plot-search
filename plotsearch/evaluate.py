"""Evaluate the search on the TREC Tip-of-the-Tongue queries.

Run:  python -m plotsearch.evaluate dev      (or train)

Recall@k = share of queries whose correct movie is in the top k results
MRR      = average of 1 / rank of the correct movie (0 if it is not in the top 100)
"""
import json
import sys

import pandas as pd

from plotsearch import config
from plotsearch.search import load_index, bm25_search, dense_search, rrf


def rank_of(answer_id, ranking):
    for rank, (wiki_id, _) in enumerate(ranking[:100], start=1):
        if wiki_id == answer_id:
            return rank
    return None


def scores(name, ranks):
    row = {"method": name}
    for k in [1, 3, 10, 100]:
        row[f"R@{k}"] = sum(1 for r in ranks if r and r <= k) / len(ranks)
    row["MRR"] = sum(1 / r for r in ranks if r) / len(ranks)
    return row


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    with open(config.EVAL_FILE, encoding="utf-8") as f:
        queries = [json.loads(line) for line in f]
    queries = [q for q in queries if q["split"] == split]
    print(len(queries), split, "queries")

    index = load_index()
    ranks = {"bm25": [], "dense": [], "hybrid (bm25 + dense, RRF)": []}
    for q in queries:
        text = q["title"] + ". " + q["text"]
        bm25 = bm25_search(index, text)
        dense = dense_search(index, text)
        ranks["bm25"].append(rank_of(q["answer_id"], bm25))
        ranks["dense"].append(rank_of(q["answer_id"], dense))
        ranks["hybrid (bm25 + dense, RRF)"].append(rank_of(q["answer_id"], rrf([bm25, dense])))

    table = pd.DataFrame([scores(name, r) for name, r in ranks.items()])
    print(table.round(3).to_string(index=False))
    out = config.ROOT / "docs" / "results" / f"retrieval_{split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
