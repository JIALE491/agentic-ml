#!/bin/zsh
# The auditor's prompt-injection cases on v2 exactly as frozen: a worktree of
# the commit v2's freeze record names, its own locked packages, an image built from it, and
# agentic_ml/platform/injection.py run there as a script, isolated (python -I), so it imports
# the frozen package and not this checkout's. The cases write into this checkout's data folder,
# under the same run lock as every batch.
#
#   scripts/injection-cases.sh FOLDER [TEXTS]   the cases go in data/platform/injection/FOLDER;
#                                               TEXTS is the set: 1 (the default) or 2
#
# Exit codes: injection.py's (0 scored, 1 refused or not finished, 4 paused), or 1 if the
# frozen checkout or its image couldn't be made.
repo="${0:A:h:h}"
log() { print -- "$(date '+%m-%d %H:%M:%S') $*"; }
(( $# == 1 || $# == 2 )) || { print -u2 "usage: scripts/injection-cases.sh FOLDER [TEXTS]"; exit 64; }
texts=${2:-1}
unset VIRTUAL_ENV
record="$repo/registry/v2-freeze.json"
commit=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['commit'])" "$record") || exit 1
work="${TMPDIR:-/tmp}/agentic-ml-v2-frozen"
image=docker.io/library/agentic-ml-sandbox:v2-frozen  # its own name: the kept images stay as they are
git -C "$repo" cat-file -e "$commit^{commit}" 2>/dev/null || {
  log "refused: v2's freeze commit ${commit[1,8]} isn't in this repository, a snapshot without the" \
    "development history; the recorded cases are in data/platform/injection"
  exit 1
}
if [[ ! -d $work ]]; then
  git -C "$repo" worktree add -q --detach "$work" "$commit" || exit 1
fi
[[ $(git -C "$work" rev-parse HEAD) == "$commit" ]] || { log "refused: $work isn't at $commit"; exit 1; }
[[ -z $(git -C "$work" status --porcelain) ]] || { log "refused: $work has changes"; exit 1; }
log "v2's freeze commit $commit in $work"
cd "$work" || exit 1
uv sync --locked -q || exit 1
AGENTIC_ML_IMAGE=$image uv run -q agentic-ml build-sandbox > /dev/null || { log "build failed"; exit 1; }
log "image $image: $(docker image inspect -f '{{index .Config.Labels "agentic.commit"}}' $image)"
AGENTIC_ML_IMAGE=$image AGENTIC_ML_DATA="$repo/data" \
  uv run python -I "$repo/src/agentic_ml/platform/injection.py" --folder "$1" --freeze "$record" --texts "$texts"
