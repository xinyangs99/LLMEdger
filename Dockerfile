# Dockerfile
FROM python:3.11-slim

# Minimal OS deps; libgomp fixes OpenMP errors with PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy your code
WORKDIR /app
COPY . /app
ENV PYTHONPATH=/app \
    TOKENIZERS_PARALLELISM=false

