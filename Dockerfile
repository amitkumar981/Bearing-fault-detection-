FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# scikit-learn wheels may require the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# requirements.txt contains the project's scientific stack.
# api-requirements.txt contains FastAPI, Uvicorn and multipart upload support.
COPY requirements.txt ./requirements.txt
COPY api-requirements.txt ./api-requirements.txt

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt -r api-requirements.txt

# Copy application code and configuration. Dataset, metadata and fitted model
# are mounted from the host at runtime; they are intentionally not baked in.
COPY api/ ./api/
COPY src/ ./src/
COPY params.yaml ./params.yaml
COPY inference.py ./inference.py

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.api:app", "--host", "0.0.0.0", "--port", "8000"]