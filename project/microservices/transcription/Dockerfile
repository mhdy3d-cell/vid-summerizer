# A Dockerfile is a recipe: each line adds a layer to the image.
FROM python:3.13-slim
WORKDIR /app

# yt-dlp needs a JavaScript runtime to read YouTube
RUN apt-get update && apt-get install -y --no-install-recommends nodejs && rm -rf /var/lib/apt/lists/*

# The packages come before the code: when only the code changes, Docker reuses this slow layer
COPY microservices/transcription/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only the files that this service needs
COPY src/transcribe.py src/
COPY microservices/transcription/main.py .

ENV PYTHONPATH=/app/src
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
