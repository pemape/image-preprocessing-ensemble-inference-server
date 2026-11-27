# Fundus Inference Server - Flask API Docker Image
FROM python:3.11-slim-bookworm

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PROCESSING_SERVICE_PORT=5000 \
    DVC_CACHE_DIR=/app/model-cache \
    DEBIAN_FRONTEND=noninteractive

# Install system dependencies for image processing
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    curl \
    make \
    build-essential \
    libgl1 \
    libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --upgrade pip "setuptools>=80,<81" wheel && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu130 && \
    pip install --no-cache-dir -r requirements.txt


# Copy the rest of the flask-app sources
COPY . .

# Create necessary directories for models, DVC cache (PVC mount point) and logs
RUN mkdir -p /app/models /app/model-cache /app/logs

# Expose Flask API port
EXPOSE ${PROCESSING_SERVICE_PORT}

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD sh -c 'curl -f "http://localhost:${PROCESSING_SERVICE_PORT}/health" || exit 1'

# Start Flask API server
CMD ["python", "fundus_inference_server.py", \
    "--preprocessing-config", "configs/preprocessing_config.yaml", \
    "--classifier-config", "configs/classifier_config.yaml", \
    "--host", "0.0.0.0"]
