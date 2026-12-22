FROM python:3.13-slim
WORKDIR /app

COPY microservices/frontend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/transcribe.py src/
COPY .streamlit .streamlit
COPY microservices/frontend/app.py microservices/frontend/client.py .

ENV PYTHONPATH=/app/src
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "8502", "--server.headless", "true", "--browser.gatherUsageStats", "false"]
