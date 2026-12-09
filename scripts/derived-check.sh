#!/bin/zsh
# The quick check before every results commit: a fresh clone regenerates every
# derived file from the tracked run files, replaying no run, and compares each with its copy.
# It takes minutes, so a gap between what a clone holds and what the reports read shows up
# before the results are committed, not in the 2-hour rebuild.
#
# The clone takes the work about to be committed: the commit, then every tracked file changed
# since and every new file git would add, as they are on disk, and without the files deleted
# since. So "the copy" is what the results commit will hold. No Docker, no model, no network.
#
#   scripts/derived-check.sh
#
# Exit codes: 0 every derived file is the same, 1 one differs or the check couldn't run.
repo="${0:A:h:h}"
work=$(mktemp -d "${TMPDIR:-/tmp}/derived-check.XXXXXX") || exit 1
log() { print -- "$(date '+%m-%d %H:%M:%S') $*"; }
cleanup() {
  rm -rf "$work"
  log "clone removed: $([[ -d $work ]] && print no || print yes)"
}
trap cleanup EXIT
trap "exit 143" TERM INT
unset VIRTUAL_ENV AGENTIC_ML_DATA

log "clone $repo at $(git -C "$repo" rev-parse --short HEAD)"
taken=$("$repo/scripts/clone-work.sh" "$repo" "$work/repo") || exit 1
log "$taken"

cd "$work/repo" || exit 1
log "the clone holds $(git ls-files --others --exclude-standard data | wc -l | tr -d ' ') new and" \
  "$(git ls-files data | wc -l | tr -d ' ') committed run files"
uv sync --locked -q || exit 1
uv run agentic-ml derived-check
code=$?
log "derived-check exit $code"
exit $code
