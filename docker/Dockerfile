FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# System deps (torch/torchvision wheels generally OK; keep minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl \
    libglib2.0-0 libsm6 libxrender1 libxext6 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install deps first (layer caching)
COPY docker/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r /app/requirements.txt


# Copy source
COPY src/ /app/

# Entrypoint
RUN chmod +x /app/entrypoint.sh

# Default ports (server uses 8080)
EXPOSE 8080

ENTRYPOINT ["/app/entrypoint.sh"]