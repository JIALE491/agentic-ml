# The API in Docker

`compose.yaml` runs the local API (docs/api.md) in a container, so the service needs no Python
on the host: only Docker, and Ollama for runs with a model.

```sh
uv run agentic-ml build-sandbox     # the sandbox image, once (or: docker compose run --rm api build-sandbox)
docker compose up --build -d        # the API, on http://127.0.0.1:8000
curl http://127.0.0.1:8000/health
docker compose run --rm api doctor  # the readiness check, from inside the container
docker compose down
```

Run these from the checkout's root: the file mounts the checkout at its own path.

**On a Mac: don't start a run on the host while the API's container is running one.** The two
can't see each other's run lock, so both would run at once on the same data (P19 in
[known-issues.md](known-issues.md)). Wait for the container's run to end, or stop the API with
`docker compose down` first.

**The container has the Docker socket mounted, so it controls Docker on this machine.** It can
start, stop and remove any container and mount any folder the host user can, which is as much
power as that user has. That is why the API answers on 127.0.0.1 only, with no authentication:
it is for local use on this machine, never for a network.

## How it fits together

| Part | Where it runs | Why |
| --- | --- | --- |
| The API (`agentic-ml serve`) | the `api` container | the service, with the locked packages |
| The sandbox, for every tool call and every scoring | the host's Docker, through its socket | the same image, limits and no network as a run from the host |
| The model | the host's Ollama, forwarded to the container's 127.0.0.1:11434 | v1's client calls that address; Ollama in a container on a Mac gets no GPU |
| The checkout: code, records, splits | mounted at its own path | the sandbox's mounts name paths the host's Docker can read |

- **127.0.0.1 only.** The port is published on the host's loopback address. The API has no
  authentication, and through the socket it controls Docker; don't publish it
  further.
- **The Docker socket,** `/var/run/docker.sock`, is mounted into the container: starting a
  sandbox for each tool call needs it.
- **Temporary folders** are made under `.container-tmp/` in the checkout, which git ignores, so
  the sandbox can mount them.

## Settings

| Variable | Default | What it sets |
| --- | --- | --- |
| `AGENTIC_ML_API_PORT` | 8000 | the host's port |
| `OLLAMA_UPSTREAM` | `host.docker.internal:11434` | where the host's Ollama answers |
| `AGENTIC_ML_IMAGE` | the `:dev` sandbox image | the sandbox image runs use |

If another program already listens on 8000, `AGENTIC_ML_API_PORT=8010 docker compose up -d`
publishes the API on 127.0.0.1:8010 instead.

**Why, on a Mac, one place runs at a time.** Docker Desktop's sharing of the checkout doesn't
enforce file locks, so the container's run lock and a harness's on the host can't see each other
(P19). Inside the service, one run at a time holds on any filesystem.

**On Linux,** Ollama listens on 127.0.0.1 by default, which a container can't reach: start it
with `OLLAMA_HOST=0.0.0.0` (it then answers on every address, so keep the host's firewall in
mind), or point `OLLAMA_UPSTREAM` at an Ollama container on the same network. Files the
container writes into the checkout belong to root.

## What it doesn't do

- No Ollama container: on a Mac it would run on the CPU, without the Metal GPU. And a run
  refuses any Ollama that isn't exactly the version its model's record names, so a
  container would have to pin that version. On Linux with a GPU, an Ollama container of that
  version, reached through `OLLAMA_UPSTREAM`, works the same as one on the host; it wasn't tried
  here.
- No hosting: one local service, one run at a time.
