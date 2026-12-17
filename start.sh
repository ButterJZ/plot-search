#!/bin/sh
# Container entry point: get everything ready, then start the web app.
set -e
python -m plotsearch.startup
exec streamlit run app.py
