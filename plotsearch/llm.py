"""Ask the local LLM which search result is the movie the user means."""
import json
import re

import requests

from plotsearch import config

# Ollama makes the model answer in exactly this JSON format
ANSWER_FORMAT = {
    "type": "object",
    "properties": {
        "movie_number": {"type": "integer"},
        "confident": {"type": "boolean"},
        "quote": {"type": "string"},
        "explanation": {"type": "string"},
    },
    "required": ["movie_number", "confident", "quote", "explanation"],
}

PROMPT = """A user is trying to find a movie they only half-remember.

What the user remembers:
"{query}"

Candidate movies with parts of their Wikipedia plot summary:
{candidates}

Which candidate is the movie the user is looking for? Answer in JSON:
- movie_number: the number of the best candidate, or 0 if none of them fits
- confident: true only if the plot clearly matches the main things the user remembers
- quote: one sentence from that movie's plot text that matches, copied word for word
- explanation: one or two sentences on why it matches (or why none fits)
Only use the plot text above, not your own knowledge."""


def ask_llm(query, results):
    candidates = ""
    for i, r in enumerate(results, start=1):
        candidates += f"\nMovie {i}: {r['title']} ({r['year']})\n"
        for p in r["passages"]:
            candidates += p + "\n"
    prompt = PROMPT.format(query=query, candidates=candidates)

    r = requests.post(config.OLLAMA_URL + "/api/chat", json={
        "model": config.LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "format": ANSWER_FORMAT,
        "think": False,   # qwen3.5 can "think" first, which is much slower
        "stream": False,
        "options": {"temperature": 0},
    })
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def simplify(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def quote_is_real(quote, passages):
    """Hallucination check: is the LLM's quote really in the plot text?"""
    q = simplify(quote)
    return len(q) > 15 and any(q in simplify(p) for p in passages)
