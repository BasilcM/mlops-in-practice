# Serving image: the model is NOT baked in. The container loads models:/churn@champion
# from the registry at startup and on /admin/reload, so promotion needs no rebuild.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_TELEMETRY=true MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY mlops ./mlops
COPY serve ./serve
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
# Set MLFLOW_TRACKING_URI to your tracking server, e.g. http://mlflow:5000
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
