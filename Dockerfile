FROM python:3.11.9-slim-bookworm AS base
WORKDIR /app
COPY requirements-serve-lock.txt .
RUN python -m pip install --no-cache-dir --require-hashes -r requirements-serve-lock.txt

FROM base AS trainer
COPY api.py scorecard.py model_artifact.py smoke_train.py ./
RUN python smoke_train.py --output /fixture-model

FROM base
LABEL org.opencontainers.image.description="Credit scorecard API with a model trained on a synthetic smoke fixture"
COPY api.py scorecard.py model_artifact.py ./
COPY --from=trainer /fixture-model/ ./artifacts/
USER 10001
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
