#!/bin/zsh
# The release rebuild: one command, from a fresh clone, with 0 model calls.
#
#   caffeinate -i zsh scripts/release.sh                      # the release rebuild, about 9 hours
#   caffeinate -i zsh scripts/release.sh v2-40983-s0-a1 ...   # a dry run on those runs alone
#
# 1. A fresh clone of HEAD, whose code must be committed. Every tracked run file is checked
#    against its manifest, and the clone installs exactly the lockfile's packages.
# 2. In the clone: every table, criterion and figure both write-ups quote, regenerated from the
#    tracked records and compared with its committed copy, and the vault's audit log checked.
# 3. A sandbox image built from the clone without the cache, under its own tag.
# 4. Seed 0 of v1 and v2 on all 20 benchmark datasets replayed on that image, each judged by
#    scripts/compare_runs.py under the exact rule against the run's folder in this checkout.
#    Ollama's log is counted before and after: the rebuild makes no model call.
#
# It holds the laptop's batch claim throughout. Its summary and the digests it ran on are kept in
# data/rebuilds/release-<time>/. The clone and the image are removed.
#
# Exit codes: 0 every file is the same and every replay passes, 2 a file or a replay differs,
# 1 it couldn't run.
repo="${0:A:h:h}"
only=("$@")
stamp=$(date +%Y%m%d-%H%M%S)
out="$repo/data/rebuilds/release-$stamp"
[[ ${#only} -gt 0 ]] && out="${TMPDIR:-/tmp}/release-dry-run-$stamp"  # never a record
work=$(mktemp -d "${TMPDIR:-/tmp}/release.XXXXXX") || exit 1
export AGENTIC_ML_IMAGE=docker.io/library/agentic-ml-sandbox:release
unset VIRTUAL_ENV AGENTIC_ML_DATA PYTHONPATH
export UV_LOCKED=1 AGENTIC_ML_BATCH=$$
log() { print -- "$(date '+%m-%d %H:%M:%S') $*"; }
sha256check() {  # shasum, or coreutils' sha256sum where shasum isn't installed
  if (( $+commands[shasum] )); then shasum -a 256 -c --quiet "$1"; else sha256sum -c --quiet "$1"; fi
}
serve_log="$repo/data/logs/ollama-serve.log"
# Ollama's chat requests so far. `grep -c` prints 0 and fails when nothing matches, so the count is
# taken as printed, and a missing log counts as 0.
chats() { local n; n=$(grep -c '/api/chat' "$serve_log" 2>/dev/null); print ${n:-0}; }
claimed=""
cleanup() {
  rm -rf "$work"
  docker image rm $AGENTIC_ML_IMAGE >/dev/null 2>&1
  [[ -n $claimed ]] && (cd "$repo" && uv run -q agentic-ml batch-claim --pid $$ --release)
  log "cleaned up: clone removed: $([[ -d $work ]] && print no || print yes);" \
    "image removed: $(docker image inspect $AGENTIC_ML_IMAGE >/dev/null 2>&1 && print no || print yes)"
}
trap cleanup EXIT
trap "exit 143" TERM INT

cd "$repo" || exit 1
changed=$(git status --porcelain -- src scripts tests docker pyproject.toml uv.lock .gitignore)
[[ -z $changed ]] || { log "uncommitted code: ${changed[1,200]}"; exit 1; }
uv run -q agentic-ml batch-claim --pid $$ || exit 1
claimed=1
head=$(git rev-parse HEAD)
# The count is evidence only if a serving Ollama writes its log there; with none listening, no
# model can be called at all. Ollama started any other way (the menu-bar app) is refused.
serving=$(lsof -nP -iTCP:11434 -sTCP:LISTEN -t 2>/dev/null | head -1)
if [[ -n $serving ]] && ! lsof -p $serving 2>/dev/null | grep -q "${serve_log:t}"; then
  log "Ollama is serving, but not into ${serve_log#$repo/}, so its calls can't be counted:" \
    "quit it, or start it with scripts/preflight.sh"
  exit 1
fi
log "release rebuild at ${head[1,7]}; Ollama's log holds $(chats) chat requests" \
  "$([[ -n $serving ]] && print "(Ollama serving into it)" || print "(no Ollama serving)")"
before=$(chats)

git clone -q "$repo" "$work/repo" || exit 1
cd "$work/repo" || exit 1
sha256check registry/data-manifest.sha256 || { log "the run files don't match the manifest"; exit 1; }
log "every one of the clone's $(wc -l < registry/data-manifest.sha256 | tr -d ' ') run files matches the manifest"
uv sync --locked -q || { log "the clone's install doesn't match uv.lock"; exit 1; }

log "build $AGENTIC_ML_IMAGE in the clone, without the cache"
uv run agentic-ml build-sandbox --no-cache 2>&1 | tail -2
[[ ${pipestatus[1]} -eq 0 ]] || exit 1

args=(--originals "$repo/data/runs" --out "$work/out")
[[ ${#only} -gt 0 ]] && args+=(--skip-records --only $only)
uv run python scripts/release_rebuild.py $args
code=$?
after=$(chats)
mkdir -p "$out" && cp -p "$work/out/summary.json" "$work/out/digests.json" "$out/" 2>/dev/null ||
  { log "the rebuild kept no summary"; exit 1; }
print -r -- "{\"commit\": \"$head\", \"model_calls\": $(( after - before )), \"exit\": $code}" > "$out/release.json"
# The folder kept, without this machine's own temp path
kept=${out#$repo/}; [[ $kept == /* ]] && kept="\$TMPDIR/${out:t}"
log "model calls during the rebuild: $(( after - before )); kept $kept"
(( after == before )) || { log "the rebuild called the model"; exit 2; }
exit $code
