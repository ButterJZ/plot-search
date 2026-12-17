# Plot Search

Find a movie you only half-remember. Describe the plot, and a local LLM picks the best
match from 42,306 Wikipedia movie plots, with a quote from the plot and a Wikipedia link.

CS 6120 NLP final project · Julian Zhou

Demo: http://34.81.216.203

## Run

```bash
docker compose up --build
```

Open http://localhost:8501. No GPU: `docker compose -f docker-compose.cpu.yml up --build`.
The first start downloads the models and data and builds the indexes, so it takes a while.

## Data

- CMU Movie Summary Corpus: https://www.cs.cmu.edu/~ark/personas/
- TREC Tip-of-the-Tongue 2023 (for evaluation): https://trec-tot.github.io/guidelines-2023
