FROM python:3.13-slim
WORKDIR /app

COPY microservices/nlp/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "import nltk; assert nltk.download('stopwords')"

COPY src/clean.py src/preprocess.py src/segment.py src/transcribe.py src/
COPY microservices/nlp/main.py .

ENV PYTHONPATH=/app/src
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
