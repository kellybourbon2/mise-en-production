FROM ubuntu:22.04

WORKDIR /app

RUN apt-get update && \
    apt-get install -y python3 python3-pip curl && \
    rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync

COPY src ./src

ENV PYTHONPATH=/app/src

CMD ["uv", "run", "uvicorn", "credit_fraud.api.app:app", "--host", "0.0.0.0", "--port", "8000"]