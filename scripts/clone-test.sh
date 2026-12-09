#!/bin/zsh
# Criterion 5's rebuild, tested as it will be run: a fresh clone of
# the last commit, its own image built without Docker's cache under a separate tag, then the
# rebuild of one system's dev runs. It takes about 2 hours.
#
# Before the clone is removed, its rebuild summary is copied out to data/rebuilds/, where
# `agentic-ml criteria` reads criterion 5's rebuild. The image is removed too.
#
#   caffeinate -i scripts/clone-test.sh [system]       # default: v1's current version
#
# Exit codes: the rebuild's, or 1 if the clone or the build failed.
repo="${0:A:h:h}"
system="${1:-}"
work=$(mktemp -d "${TMPDIR:-/tmp}/clone-test.XXXXXX") || exit 1
export AGENTIC_ML_IMAGE=docker.io/library/agentic-ml-sandbox:rebuild
unset VIRTUAL_ENV AGENTIC_ML_DATA
export UV_LOCKED=1  # every uv command installs exactly the lockfile's packages
log() { print -- "$(date '+%m-%d %H:%M:%S') $*"; }
cleanup() {
  if [[ -d $work/repo/data/rebuilds ]]; then
    mkdir -p "$repo/data/rebuilds"
    for kept in "$work"/repo/data/rebuilds/*/{summary,digests}.json(N); do
      mkdir -p "$repo/data/rebuilds/${kept:h:t}"
      cp -p "$kept" "$repo/data/rebuilds/${kept:h:t}/" &&
        log "kept data/rebuilds/${kept:h:t}/${kept:t}"
    done
  fi
  rm -rf "$work"
  docker image rm $AGENTIC_ML_IMAGE >/dev/null 2>&1
  log "cleaned up: clone removed: $([[ -d $work ]] && print no || print yes);" \
    "image removed: $(docker image inspect $AGENTIC_ML_IMAGE >/dev/null 2>&1 && print no || print yes)"
}
trap cleanup EXIT
trap "exit 143" TERM INT

log "clone into $work/repo at $(git -C "$repo" rev-parse --short HEAD)"
git clone -q "$repo" "$work/repo" || exit 1
cd "$work/repo" || exit 1
uv sync --locked -q || { log "the clone's install doesn't match uv.lock"; exit 1; }
[[ -n $system ]] || system=$(uv run python -c 'from agentic_ml.harness.versions import versioned
print(versioned("v1"))') || exit 1
log "the clone holds $(git ls-files data | wc -l | tr -d ' ') run files"
log "build $AGENTIC_ML_IMAGE without the cache"
uv run agentic-ml build-sandbox --no-cache 2>&1 | tail -3
[[ ${pipestatus[1]} -eq 0 ]] || exit 1
changed=$(git status --porcelain)
[[ -z $changed ]] || { log "the build changed the clone: $changed"; exit 1; }
log "the clone is unchanged after the build"
# A version that took an older one's runs has none of its own: its clone test rebuilds
# those runs on its code, where every request must be the recorded one.
# Only a rebuild folder this script's rebuild made counts: a clean clone holds the tracked
# summaries of earlier rebuilds, and the newest of those is no evidence.
made_since() {  # pattern, the folders there before: the one new folder, or nothing
  local now=(${~1}(N/)) found=()
  for f in $now; do (( ${${(P)2}[(Ie)$f]} )) || found+=($f); done
  (( ${#found} == 1 )) && print -r -- $found[1]
}
took=$(uv run python -c 'import json, sys
from agentic_ml.harness.versions import versioned
from agentic_ml.paths import V1_DEV
last = json.loads(V1_DEV.read_text())["measurements"][-1]
if versioned("v1") == sys.argv[1] and last.get("took_runs_of"):
    print(last["took_runs_of"][-1])' "$system")
if [[ -n $took ]]; then
  log "rebuild $took on $system's code"
  before=(data/rebuilds/on-$system-$took-*(N/))
  uv run agentic-ml rebuild --system "$took" --on-current-code
  code=$?
  latest=$(made_since "data/rebuilds/on-$system-$took-*" before)
else
  log "rebuild $system"
  before=(data/rebuilds/$system-*(N/))
  uv run agentic-ml rebuild --system "$system"
  code=$?
  latest=$(made_since "data/rebuilds/$system-*" before)
fi
log "rebuild exit $code"
# the digests the clone ran on, beside its summary, for the freeze's clone check
[[ -n $latest ]] || { log "no rebuild folder: the clone check has nothing to read"; exit 1; }
uv run agentic-ml freeze-digests > "$latest/digests.json" ||
  { rm -f "$latest/digests.json"; log "the digests weren't written"; exit 1; }
log "digests written to $latest/digests.json"
exit $code
