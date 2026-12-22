FROM python:3.13-slim
WORKDIR /app

# Free fonts for the PDF
RUN apt-get update && apt-get install -y --no-install-recommends fonts-liberation && rm -rf /var/lib/apt/lists/*

COPY microservices/export/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/export.py src/transcribe.py src/
COPY microservices/export/main.py .

ENV PYTHONPATH=/app/src
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
