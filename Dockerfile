# Search API: ONNX Runtime on CPU (Linux, portable). The index and the encoder are mounted.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# Same layout as on your machine, so ../../platform/mlops-platform resolves the same way
COPY --from=platform pyproject.toml README.md /srv/platform/mlops-platform/
COPY --from=platform src /srv/platform/mlops-platform/src

WORKDIR /srv/projects/visual-search

# 1) Dependencies only (cached until pyproject.toml / uv.lock change).
#    On Linux the lock picks CPU PyTorch and onnxruntime; TensorRT is Windows-only here.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) The project's code
COPY src ./src
RUN uv sync --frozen --no-dev

ENV SEARCH_RUNTIME=onnxruntime \
    SEARCH_INDEX_DIR=/srv/models/index \
    SEARCH_ONNX_DIR=/srv/models/onnx \
    SEARCH_QUERY_LOG=/srv/monitoring/queries.jsonl

EXPOSE 8001
CMD ["uvicorn", "visual_search.api:app", "--host", "0.0.0.0", "--port", "8001"]