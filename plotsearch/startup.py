"""Runs when the app container starts: get the models, data and indexes ready.

Every step is skipped if its output already exists, so only the first start is slow.
"""
import subprocess
import sys
import time

import requests

from plotsearch import config


def run(module):
    print("running", module, flush=True)
    subprocess.run([sys.executable, "-m", module], check=True)


def main():
    # 1. wait for the Ollama container
    for _ in range(150):
        try:
            requests.get(config.OLLAMA_URL)
            break
        except requests.ConnectionError:
            time.sleep(2)

    # 2. download the two models (only the first time)
    installed = [m["name"] for m in requests.get(config.OLLAMA_URL + "/api/tags").json()["models"]]
    for model in [config.EMBED_MODEL, config.LLM_MODEL]:
        if model in installed:
            continue
        print("downloading model", model, flush=True)
        requests.post(config.OLLAMA_URL + "/api/pull",
                      json={"model": model, "stream": False}).raise_for_status()

    # 3. data and indexes
    if not config.PASSAGES_FILE.exists() or not config.EVAL_FILE.exists():
        run("plotsearch.download_data")
        run("plotsearch.prepare_data")
        run("plotsearch.build_eval_set")
    if not config.BM25_DIR.exists() or not config.DENSE_FILE.exists():
        run("plotsearch.build_indexes")

    # 4. load both models into GPU memory now, so the first search is not slow
    requests.post(config.OLLAMA_URL + "/api/embed",
                  json={"model": config.EMBED_MODEL, "input": ["hi"]})
    requests.post(config.OLLAMA_URL + "/api/generate",
                  json={"model": config.LLM_MODEL, "prompt": "hi", "think": False, "stream": False})
    print("ready", flush=True)


if __name__ == "__main__":
    main()
