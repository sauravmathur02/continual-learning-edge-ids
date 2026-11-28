# ==============================================================================
# Continual Learning Edge IDS - Production Container Dockerfile
# Multi-stage build: Frontend compilation -> Lightweight Python Edge Runtime
# ==============================================================================

# ------------------------------------------------------------------------------
# Stage 1: Frontend Build Stage
# ------------------------------------------------------------------------------
FROM node:20-alpine AS frontend-builder

WORKDIR /build

# Copy frontend dependency manifests
COPY frontend/package.json frontend/package-lock.json* ./

# Install npm dependencies
RUN npm ci || npm install

# Copy frontend source code and configuration
COPY frontend/ ./

# Build optimized static distribution
RUN npm run build

# ------------------------------------------------------------------------------
# Stage 2: Production Python Edge Runtime
# ------------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# Set operational environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    HOST=0.0.0.0 \
    DEVICE=cpu \
    LOG_LEVEL=info

WORKDIR /app

# Install curl for container healthcheck and security updates
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definition
COPY requirements.txt .

# Install PyTorch CPU wheel first to prevent downloading 2.5GB CUDA packages,
# followed by other application dependencies.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Create dedicated non-root application user and group
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/bash -m appuser

# Copy application source code and configurations
COPY configs/ ./configs/
COPY src/ ./src/
COPY models/ ./models/
COPY experiments/ ./experiments/
COPY data/samples/ ./data/samples/
COPY tests/ ./tests/

# Copy built frontend assets from builder stage
COPY --from=frontend-builder /build/dist ./frontend/dist

# Secure file permissions:
# - appuser owns /app
# - models/ and experiments/ are strictly read-only (555: r-xr-xr-x)
# - logs directory is writable (775)
RUN mkdir -p /app/logs && \
    chown -R appuser:appgroup /app && \
    chmod -R 555 /app/models && \
    chmod -R 555 /app/experiments && \
    chmod -R 555 /app/tests && \
    chmod 775 /app/logs

# Switch to non-root user
USER appuser

# Expose edge REST API port
EXPOSE 8000

# Container healthcheck
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Non-reloading production Uvicorn entrypoint bound to 0.0.0.0
CMD ["uvicorn", "src.edge.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

