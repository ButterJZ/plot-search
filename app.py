"""Plot Search web page.  Run:  streamlit run app.py"""
import time

import streamlit as st

from plotsearch.llm import ask_llm, quote_is_real
from plotsearch.search import load_index, search

# example question (The Avengers, 2012) for the "Try an example" button
EXAMPLE = ("Superheroes who argue a lot must work as a team to stop an alien invasion of "
           "New York through a portal, and one of them carries a nuclear missile into space.")


@st.cache_resource  # load the indexes only once, not on every click
def get_index():
    return load_index()


def movie_link(r):
    name = f"{r['title']} ({r['year']})" if r["year"] else r["title"]
    return f"[{name}](https://en.wikipedia.org/?curid={r['wiki_id']})"


st.title("Plot Search")
st.write("Describe a movie you half-remember and I will try to find it. "
         "Covers 42,306 movies with a Wikipedia plot summary (up to 2012).")

# the button has to come before the text box, because Streamlit can only
# change the box's text before the box is drawn
if st.button("Try an example"):
    st.session_state["query"] = EXAMPLE

query = st.text_area("What do you remember about the movie?", key="query")

if st.button("Search"):
    if len(query.split()) < 3:
        st.warning("Please write a few more words.")
        st.stop()

    start = time.time()
    with st.spinner("Searching..."):
        results = search(get_index(), query, top_k=5)
        answer = ask_llm(query, results[:3])

    # 1. the LLM's answer
    st.header("Best guess")
    number = answer["movie_number"]
    if 1 <= number <= 3:
        best = results[number - 1]
        st.subheader(movie_link(best))
        if not answer["confident"]:
            st.warning("Not confident: the plot only partly matches your description.")
        st.write(answer["explanation"])
        if quote_is_real(answer["quote"], best["passages"]):
            st.success(f'From the plot: "{answer["quote"]}"')
        else:
            st.error("The model's quote is not in the plot text, so check the passages below.")
    else:
        st.warning("None of the results seems to fit. " + answer["explanation"])

    # 2. the search results with the passages they were found by
    st.header("Search results")
    for i, r in enumerate(results, start=1):
        st.markdown(f"**{i}. {movie_link(r)}**")
        for p in r["passages"]:
            st.caption(p)

    st.write(f"Answered in {time.time() - start:.1f} s")
