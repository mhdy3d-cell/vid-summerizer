FROM python:3.13-slim
WORKDIR /app

COPY microservices/summarization/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/textrank.py src/bart_summarizer.py src/hybrid.py src/transcribe.py src/clean.py src/preprocess.py src/
COPY microservices/summarization/main.py .

ENV PYTHONPATH=/app/src
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
