# The API's image: `agentic-ml serve` in a container, beside the host's Docker
# and Ollama. It holds the locked Python packages, the Docker CLI and nothing of the project's
# code: compose.yaml mounts the checkout at its own path, so the sandbox's mounts name paths the
# host's Docker can see. The base is the sandbox's, pinned by digest.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

# git: a run records its commit. socat: v1's client calls Ollama at 127.0.0.1:11434 (its own
# code), so the container forwards that port to the host's. procps: the harness reads ps.
# libgomp1: LightGBM's library loads it on import, as in the sandbox's image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git socat procps libgomp1 \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
    && echo "deb [signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian trixie stable" \
       > /etc/apt/sources.list.d/docker.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends docker-ce-cli \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

# The locked packages, without the project, which is the mounted checkout's own src/.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock README.md /build/
RUN cd /build && uv sync --locked --no-install-project --no-dev && rm -rf /build
ENV PATH=/opt/venv/bin:$PATH

COPY docker/api-entrypoint.sh /usr/local/bin/api-entrypoint
ENTRYPOINT ["api-entrypoint"]
CMD ["serve", "--port", "8000"]
