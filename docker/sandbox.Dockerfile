# The sandbox image: the pinned ML stack and this package, nothing else.
# Build with `uv run agentic-ml build-sandbox`; requirements come from uv.lock.
# The base is pinned by digest, and moves only in a commit.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements-sandbox.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY src/agentic_ml /opt/agentic/agentic_ml

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin runner
USER runner
# A fixed hash seed keeps the order of sets of strings the same in every run, so a replay can
# follow its run.
ENV PYTHONPATH=/opt/agentic \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp
WORKDIR /tmp
