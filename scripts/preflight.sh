#!/bin/zsh
# The preflight before every batch. It runs before
# scripts/workbatch.sh, which it leaves as v1.v13's results ran it, and refuses unless all hold:
#
#   - free disk space is at least 10 GB;
#   - Docker finds the sandbox image by its full name, and its label matches the code;
#   - Ollama is running and serves v1's model with the recorded version and digest;
#   - the run lock is free, and no batch is running from any folder;
#   - the Mac is on mains power and its lid is open;
#   - there is no pause file;
#   - and the checks that need the code, on every step from <step> to <last>
#     (src/agentic_ml/harness/preflight.py): the code committed, the image built
#     from the checkout's committed code, the laptop free across checkouts, the splits sealed,
#     the freeze records as the steps need, OpenML and Docker's room for a fresh clone's build.
#
# A refusal goes to the batch's log, with the reason, and out as a notification. When every check
# passes, it prints the batch's time estimate and the status command for that log.
#
#   scripts/preflight.sh <step> <last> <log> && scripts/workbatch.sh <step> <last> >> <log> 2>&1
#
# Exit codes: 0 every check passed, 1 a check failed.
cd "${0:A:h}/.." || exit 1
unset VIRTUAL_ENV
step=${1:?a step}; last=${2:?the last step}; logfile=${3:?a log file}
mkdir -p "${logfile:h}"
log() { print -- "$(date '+%m-%d %H:%M:%S') preflight: $*" | tee -a "$logfile"; }

# The time estimates, in laptop hours, and their basis.
typeset -A hours=(
  dev-v2 4.1 freeze-gate 2.3 freeze-leaks 1.3 freeze-clone 4.4 week11 52
  freeze-gate-v2 2.6 freeze-leaks-v2 1.0 freeze-clone-v2 2.6
)
typeset -A basis=(
  dev-v2 "the v2 dev rehearsal: 4.09 h for the same 24 runs"
  freeze-gate "v1.v13's gate rerun: 2.3 h on 26 Nov"
  freeze-leaks "v1.v13's dev leak suite: 1.3 h on 26 Nov"
  freeze-clone "v1.v13's clone test, 2.1 h, with v2's 24 dev runs replayed beside v1's"
  freeze-gate-v2 "v1.v13's gate rerun, 2.3 h, with the auditor's calls in each of 9 runs"
  freeze-leaks-v2 "v1.v13's dev leak suite, 1.3 h; v2's cases run the auditor alone"
  freeze-clone-v2 "replays of 24 dev runs, 1.7 to 2.2 h, with the auditor's, and a build"
  week11 "v2's 60 runs at about 24 h, its leak suite at 2.6 h, the pairs at about 25 h (ADR 0120)"
)

failed=()
fail() { failed+=("$1"); log "refused: $1"; }

# Disk space: at least 10 GB free, and still 10 GB once the batch's steps have written what they
# write: run folders, cases, logs, a clone and Docker's image, build cache and VM
# disk, from the sizes of the dev pass and v1's benchmark runs. The uv cache doesn't grow: installs are locked.
typeset -A disk_gb=(
  dev-v2 0.5 freeze-gate-v2 0.2 freeze-leaks-v2 0.1 freeze-clone-v2 4.5 week11 3.0
)
free_gb=$(df -Pk / | awk 'NR==2 {print int($4 / 1048576)}')  # POSIX output, on macOS and Linux
(( free_gb >= 10 )) && log "disk: ${free_gb} GB free" || fail "only ${free_gb} GB free, under 10 GB"

# The pause file.
[[ -e data/PAUSE ]] && fail "data/PAUSE is there, from $(date -r data/PAUSE): remove it with rm data/PAUSE" || log "no pause file"

# Power and lid: a Mac's from pmset and ioreg; on Linux, mains power from /sys where the machine
# has a battery, and no lid to check.
if (( $+commands[pmset] )); then
  pmset -g batt | grep -q "'AC Power'" && log "on mains power" || fail "the Mac is on battery"
  ioreg -r -k AppleClamshellState -d 4 | grep -q '"AppleClamshellState" = No' &&
    log "the lid is open" || fail "the lid is closed"
elif grep -qx Battery /sys/class/power_supply/*/type(N) /dev/null; then
  grep -qx 1 /sys/class/power_supply/{AC,ADP,ACAD}*/online(N) /dev/null &&
    log "on mains power" || fail "the machine is on battery"
else
  log "no battery: power not checked"
fi

# No batch from any folder, and the run lock free.
# A batch's own process, as launched: not a shell whose command only names the script
batch='^([^ ]*/)?(zsh|caffeinate)( -i)?( zsh)? ([^ ]*/)?scripts/workbatch\.sh( |$)'
if pgrep -f "$batch" >/dev/null; then
  fail "a batch is running: $(pgrep -fl "$batch" | head -1)"
else
  log "no batch running"
fi
uv run -q python - <<'EOF' 2>>"$logfile"
import fcntl, sys
from agentic_ml.paths import data_root
handle = (data_root() / "harness.lock").open("a")
try:
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit(1)
EOF
if (( $? == 0 )); then
  log "the run lock is free"
else
  holder=$(lsof -t data/harness.lock 2>/dev/null | head -1)
  fail "the run lock data/harness.lock is held by process ${holder:-unknown} ($(ps -o command= -p ${holder:-0} 2>/dev/null | cut -c1-80)): a lock goes when its process ends, so let it end, or end it with kill ${holder:-<pid>}"
fi

# The image, by its full name, with the code's label.
if out=$(uv run -q python -c 'from agentic_ml.sandbox import docker; docker.check_image(); print(docker.IMAGE)' 2>&1); then
  log "the image: $(print -r -- "$out" | tail -1), its label matches the code"
else
  fail "the image: $(print -r -- "$out" | tail -1)"
fi

# Ollama: started with the runs' settings if it isn't answering, as the batch does, then checked against v1's model record.
if ! curl -sf -m 5 http://127.0.0.1:11434/api/version >/dev/null; then
  log "Ollama isn't answering: starting it with the runs' settings"
  OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
    OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
    nohup ollama serve >> data/logs/ollama-serve.log 2>&1 &
  for _ in {1..30}; do curl -sf -m 2 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
fi
if out=$(uv run -q python -c '
from agentic_ml.agents import ollama, systems
r = systems.model_record()
ollama.check_served(r.name, str(r.ollama_version), str(r.model_digest))
print(f"{r.name}, Ollama {r.ollama_version}, {str(r.model_digest)[:12]}")' 2>&1); then
  log "Ollama serves $(print -r -- "$out" | tail -1)"
else
  fail "Ollama: $(print -r -- "$out" | tail -1)"
fi

# The checks that need the code (src/agentic_ml/harness/preflight.py), on every
# step from <step> to <last> in the batch's own order.
eval "$(sed -n '/^steps=(/,/)$/p' scripts/workbatch.sh)"
if (( ! ${steps[(Ie)$step]} || ! ${steps[(Ie)$last]} || ${steps[(Ie)$step]} > ${steps[(Ie)$last]} )); then
  fail "no steps from $step to $last in scripts/workbatch.sh"
else
  range=(${steps[${steps[(Ie)$step]},${steps[(Ie)$last]}]})
  need=0
  for s in $range; do (( need += ${disk_gb[$s]:-0} )); done
  if (( free_gb - need < 10 )); then
    fail "the steps write about $(printf %.1f $need) GB: ${free_gb} GB free would leave under 10 GB"
  else
    log "disk: the steps write about $(printf %.1f $need) GB, leaving about $(printf %.0f $(( free_gb - need ))) GB"
  fi
  out=$(uv run -q python -c 'import sys
from agentic_ml.harness import preflight
sys.exit(preflight.main(sys.argv[1:]))' $range 2>&1)
  code=$?
  while IFS= read -r line; do
    if found=$(print -r -- "$line" | uv run -q python -c 'import json, sys
e = json.loads(sys.stdin.read())
print(e["check"] + (": " + "; ".join(e["refusals"]) if e["refusals"] else ""))
sys.exit(1 if e["refusals"] else 0)' 2>/dev/null); then
      log "$found"
    elif [[ -n $found ]]; then
      fail "$found"
    else
      fail "the code's checks: $line"
    fi
  done <<< "$out"
  (( code == 0 || ${#failed} )) || fail "the code's checks exited $code"
fi

if (( ${#failed} )); then
  scripts/notify.sh "Batch refused" "${${(j:; :)failed}[1,230]}" || log "the notification didn't go out"
  exit 1
fi
if [[ -n ${hours[$step]} ]]; then
  log "passed. Estimate for $step: ${hours[$step]} laptop hours, from ${basis[$step]}"
else
  log "passed. No recorded estimate for $step: give one before starting it"
fi
log "status: grep -E '^[0-9-]+ [0-9:]+ ' $logfile | tail -3"
