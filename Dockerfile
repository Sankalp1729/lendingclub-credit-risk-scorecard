FROM python:3.11.9-slim-bookworm AS trainer
WORKDIR /app
COPY requirements-lock.txt .
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-lock.txt
COPY api.py scorecard.py model_artifact.py smoke_train.py ./
RUN python smoke_train.py --output /fixture-model

FROM python:3.11.9-slim-bookworm
WORKDIR /app
LABEL org.opencontainers.image.description="Credit scorecard API with a model trained on a synthetic smoke fixture"
COPY requirements-serve-lock.txt .
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-serve-lock.txt
COPY api.py scorecard.py model_artifact.py ./
COPY --from=trainer /fixture-model/ ./artifacts/
USER 10001
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
