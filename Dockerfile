FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

RUN uv venv /opt/venv && \
    uv pip install --python /opt/venv/bin/python \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.15.0" "torchvision>=0.29.2" && \
    uv pip install --python /opt/venv/bin/python \
        "dvc>=3.67.1" "loguru>=0.7.3" "mlflow>=3.18.0" \
        "numpy>=2.5.4" "pandas>=3.1.0" "pyyaml>=6.0" "tqdm>=4.70.1" \
        "onnx>=1.23.2" "onnxruntime>=1.32.0" "onnxscript>=0.7.2"

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv pip install --python /opt/venv/bin/python --no-deps -e .

RUN git config --global --add safe.directory /app
