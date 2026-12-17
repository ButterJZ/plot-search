# Image for the Plot Search web app (the LLM runs in a separate Ollama container).

# Start from an official slim Python 3.12 image
FROM python:3.12-slim

# All following commands run inside /app in the image
WORKDIR /app

# Install Python packages first. Docker caches this layer, so changing our code
# later does not reinstall everything.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy our code into the image
COPY plotsearch/ plotsearch/
COPY app.py start.sh ./
# Remove Windows line endings (CRLF) in case the file was edited on Windows, then make it executable
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

# Streamlit's port
EXPOSE 8501

# On start: prepare data/models (if missing), then launch the web page
CMD ["./start.sh"]
