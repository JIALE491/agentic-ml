#!/bin/zsh
# A rebuild of runs made on an older commit, which must be in this repository's history: the
# code from that commit, the run files from the newest one. When main carries code that changed
# after a system's runs, v2's harness say, each system's runs replay at the commit they were
# frozen at. Then the results table is built from every record at the newest commit and compared with
# its committed copy.
#
#   caffeinate -i scripts/release-rebuild.sh <system> <commit> [role]   # role: dev (default)
#
# 1. A fresh clone of HEAD. Every tracked run file is checked against its manifest.
# 2. A worktree of <commit>. Its data folder takes its own tracked files, and every run file
#    tracked at HEAD but not at <commit>, so the old code sees the newer runs. A run file tracked
#    at both must be the same, but for the vault's audit log, which only grows.
# 3. In the worktree: its own image, built without the cache under a separate tag, and its own
#    `agentic-ml rebuild` of <system>'s runs. <commit> must hold the rebuild command.
# 4. At HEAD: the results table, regenerated from every record and compared with its copy.
#
# The rebuild's summary is copied out to data/rebuilds/release-<system>-<commit>-<time>/ with a
# release.json saying what ran where. The clone and the image are removed.
#
# Exit codes: 0 every run replays exactly and the results tables at HEAD are the same, 2 a replay
# or a table differs, 1 the script couldn't run.
repo="${0:A:h:h}"
system=$1 commit=$2 role=${3:-dev}
[[ -n $system && -n $commit ]] || { print "usage: release-rebuild.sh <system> <commit> [role]"; exit 1; }
work=$(mktemp -d "${TMPDIR:-/tmp}/release-rebuild.XXXXXX") || exit 1
export AGENTIC_ML_IMAGE=docker.io/library/agentic-ml-sandbox:release
unset VIRTUAL_ENV AGENTIC_ML_DATA
export UV_LOCKED=1  # every uv command installs exactly the lockfile's packages
log() { print -- "$(date '+%m-%d %H:%M:%S') $*"; }
sha256check() {  # shasum, or coreutils' sha256sum where shasum isn't installed
  if (( $+commands[shasum] )); then shasum -a 256 -c --quiet "$1"; else sha256sum -c --quiet "$1"; fi
}
kept=""
cleanup() {
  rm -rf "$work"
  docker image rm $AGENTIC_ML_IMAGE >/dev/null 2>&1
  log "cleaned up: clone removed: $([[ -d $work ]] && print no || print yes);" \
    "image removed: $(docker image inspect $AGENTIC_ML_IMAGE >/dev/null 2>&1 && print no || print yes)"
}
trap cleanup EXIT
trap "exit 143" TERM INT

head=$(git -C "$repo" rev-parse HEAD)
log "clone $repo at ${head[1,7]}"
git clone -q "$repo" "$work/head" || exit 1
cd "$work/head" || exit 1
full=$(git rev-parse --verify "$commit^{commit}") || { log "no commit $commit: this repository is a snapshot without the development history"; exit 1; }
sha256check registry/data-manifest.sha256 || { log "the run files don't match the manifest"; exit 1; }
log "every run file at ${head[1,7]} matches its manifest"

git worktree add -q --detach "$work/old" "$full" || exit 1
log "worktree at ${full[1,7]}"
cd "$work/old" || exit 1
ours=("${(@f)$(git -C "$work/head" ls-files data)}")
theirs=("${(@f)$(git ls-files data)}")
typeset -A at_old
for name in $theirs; do at_old[$name]=1; done
added=0 differ=()
for name in $ours; do
  if (( ${+at_old[$name]} )); then
    [[ $name == data/audit.jsonl || $name == data/audit-*.jsonl ]] && continue  # they grow
    cmp -s "$work/head/$name" "$name" || differ+=($name)
  else
    mkdir -p "${name:h}" && cp -p "$work/head/$name" "$name" || exit 1
    (( added++ ))
  fi
done
(( ${#differ} == 0 )) || { log "run files changed after ${full[1,7]}: ${differ[1,5]}"; exit 1; }
log "the worktree keeps its ${#theirs} run files and takes $added newer ones from ${head[1,7]}"
# a worktree names its checkout: this one's test reads stay in its own log
print '{"name": "release"}' > data/checkout.json

log "build $AGENTIC_ML_IMAGE at ${full[1,7]}, without the cache"
uv sync --locked -q || exit 1
uv run agentic-ml build-sandbox --no-cache 2>&1 | tail -3
[[ ${pipestatus[1]} -eq 0 ]] || exit 1
role_args=()
[[ $role == dev ]] || role_args=(--role $role)
# Only a rebuild folder this script's rebuild made counts: a clean clone holds the tracked
# summaries of earlier rebuilds, and the newest of those is no evidence.
made_since() {  # pattern, the folders there before: the one new folder, or nothing
  local now=(${~1}(N/)) found=()
  for f in $now; do (( ${${(P)2}[(Ie)$f]} )) || found+=($f); done
  (( ${#found} == 1 )) && print -r -- $found[1]
}
log "rebuild $system's $role runs at ${full[1,7]}"
before=(data/rebuilds/$system-*(N/))
uv run agentic-ml rebuild --system "$system" $role_args
code=$?
log "rebuild exit $code"
latest=$(made_since "data/rebuilds/$system-*" before)
if [[ -n $latest ]]; then
  out="$repo/data/rebuilds/release-$system-${full[1,7]}-${latest:t:s/$system-/}"
  mkdir -p "$out" && cp -p "$latest/summary.json" "$out/" || exit 1
  print -r -- "{\"system\": \"$system\", \"role\": \"$role\", \"commit\": \"$full\", \"head\": \"$head\", \"run_files_kept\": ${#theirs}, \"run_files_added\": $added, \"rebuild_exit\": $code}" > "$out/release.json"
  log "kept ${out#$repo/}"
fi

cd "$work/head" || exit 1
log "the results table at ${head[1,7]}"
uv sync --locked -q || exit 1
cp registry/results-*.json "$work/" || exit 1
uv run agentic-ml results-table >/dev/null || exit 1
same=1
for file in registry/results-*.json; do
  if cmp -s "$file" "$work/${file:t}"; then log "$file: the same"; else log "$file: DIFFERS"; same=0; fi
done
[[ -n $out ]] && print -r -- "{\"results_table_same\": $([[ $same == 1 ]] && print true || print false)}" > "$out/table.json"
# The old commit's rebuild also compares its own tables, made before the newer runs, so its exit
# is 2 whenever runs were added since: the replays are judged from its summary, and the tables
# here at HEAD.
[[ -n $latest ]] || { log "the rebuild kept no summary"; exit 1; }
replayed=$(uv run python -c 'import json, sys
s = json.load(open(sys.argv[1]))
print(int(s["runs"] > 0 and s["passed"] == s["exact"] == s["runs"]))' "$out/summary.json") || exit 1
log "replays: $([[ $replayed == 1 ]] && print "every run exact" || print "not every run exact")"
(( code == 0 || code == 2 )) || exit 1
(( replayed == 1 && same == 1 )) && exit 0
exit 2
