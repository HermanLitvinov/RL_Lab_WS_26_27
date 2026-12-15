# Linux dev environment: stormpy ships no Windows wheels and cannot be built with MSVC.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

# Keep the venv outside the bind-mounted repo so it never clashes with a Windows .venv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src

WORKDIR /app

# Install only the locked third-party dependencies (cached as long as the lockfile is unchanged)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project \
 && uv pip install --python /opt/venv jupyterlab

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--ServerApp.token=", "--ServerApp.password=", "--notebook-dir=/app"]
