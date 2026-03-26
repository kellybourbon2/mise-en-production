FROM ubuntu:22.04

# Install Python
RUN apt-get update && \
    apt-get install -y python3 python3-pip curl && \
    rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# Working directory
WORKDIR /app

# Copy dependency files first
COPY pyproject.toml uv.lock README.md ./

# Copy source code
COPY src ./src

# Install dependencies
RUN uv sync

# Expose port
EXPOSE 8000

# Start FastAPI
CMD ["uv", "run", "uvicorn", "credit_fraud.api.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]