FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MGG_DB_URL=sqlite:////data/mgg.db \
    MGG_MLFLOW_TRACKING_URI=sqlite:////data/mlflow.db \
    MGG_MLFLOW_ARTIFACT_ROOT=/data/mlruns \
    MGG_POLICY_FILE=/app/policies/gates.yaml \
    MGG_EVALS_DIR=/app/evals

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY policies ./policies
COPY evals ./evals
COPY examples ./examples

RUN useradd --create-home --uid 10001 mgg && mkdir -p /data && chown mgg /data
USER mgg
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["mgg", "serve", "--host", "0.0.0.0", "--port", "8000"]
