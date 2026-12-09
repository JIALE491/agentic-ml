#!/bin/zsh
# The first batch under the work budget, restarted: the
# memory test, the model checks, the pick, the pilot, FLAML under load, the FLAML and no-LLM
# dev reruns, then criterion 3's margin. The machine stays in normal use.
#
# No step falls back to a default. A step that fails, or that a stop rule stops,
# skips every step that needs it. The steps that need no model (flaml, reruns and margin) still
# run, and then the batch stops. A macOS notification says when a step fails, and when the batch
# pauses, stops or finishes, with the step and the reason.
#
# Run it from a Terminal window, so it doesn't depend on any other session. To pause it,
# `touch data/PAUSE`: it stops before its next run. To resume, run `scripts/workbatch.sh <step>`
# with one of: memory checks pick probe runs audit replay case flaml reruns margin. The steps
# before it count as done, from what they recorded. `scripts/workbatch.sh <step> <last>` stops
# after <last>.
#
# The gate's steps run v1 under its current version. A run already final is
# never repeated.
#
# After margin come v1's development steps, which run only when named, as
# in `scripts/workbatch.sh leaks report`: the dev leak suite on v1 and the no-LLM baseline's
# rule, v1 on every dev dataset, and v1's dev results next to FLAML's and
# the no-LLM baseline's, with their scores against the work they spent. Then `validation`: the
# same leak suite on the validation datasets, which judge what was tuned on dev.
#
# Then the rehearsals of two freeze checks on v1's current version, named as in
# `scripts/workbatch.sh rehearse-gate rehearse-leaks`: the gate's 9 runs again under the current
# harness, and v1's dev leak cases again as a breakage check. Each keeps its runs or cases in its
# own folder under data/freeze-checks/, and is recorded as a rehearsal: neither counts at the
# freeze.
#
# Then three checks of a version that only adds switches, named as in
# `scripts/workbatch.sh on-code ablation`: `on-code` replays the last version's dev runs on this
# version's code, where every request must be the recorded one; `release` rebuilds a system's
# runs at an older commit, through scripts/release-rebuild.sh, with RELEASE="<system> <commit>"
# set; `ablation` runs the gate's 9 pilot runs with feedback off, unscored for any decision.
#
# Then the three checks the version to freeze must pass, named as in
# `scripts/workbatch.sh freeze-gate freeze-clone`: the gate again, the dev leak suite as a
# breakage check, and a full clone test. They count at the freeze. A check that fails skips the
# ones after it. The freeze itself, `agentic-ml freeze --confirm`, is run and committed by hand.
#
# Last, each benchmark week's batch, named alone, as in
# `scripts/workbatch.sh week6 week6`: its runs in the order `agentic-ml week-plan` gives, two
# passes, the second for the runs the harness stopped. A run that breaks is reported and the
# week goes on; only 3 runs in a row that break stop it. Then week 6's benchmark leak suite, its
# criteria and the results table, or week 8's results table. The harness refuses every one of
# them before v1's freeze.
#
# In v2's checkout, `calibrate` runs the pairs' dev calibration on the frozen v1,
# and `week11` runs v2's benchmark pass, v2's benchmark leak suite, then the pairs, all under v2's
# freeze record, which the harness needs first. `rehearse-v2` runs, before the freeze and as
# rehearsals that set nothing, the pairs at the easiest level, 18 per system,
# then v2's 24 dev runs, both on v1's current version. `dev-v2` is v2's dev pass itself, scored
# without the columns its training left out: v2 on every dev dataset, 3 seeds,
# and none may fail.
#
# Exit codes: 0 every step ran, 3 the batch stopped with steps failed or skipped, 4 paused.
cd "${0:A:h}/.." || exit 1
mkdir -p data/logs
cli=(uv run agentic-ml)
export UV_LOCKED=1  # every uv command installs exactly the lockfile's packages
steps=(memory checks pick probe runs audit replay case flaml reruns margin leaks dev report validation
       rehearse-gate rehearse-leaks on-code ablation release freeze-gate freeze-leaks freeze-clone
       week6 week8 calibrate week11 rehearse-v2 dev-v2 freeze-gate-v2 freeze-leaks-v2
       freeze-clone-v2)
# What each step needs. The steps that need no model need none of the model's steps.
typeset -A needs=(
  memory "" checks memory pick checks probe pick runs pick audit runs replay runs case pick
  flaml "" reruns "" margin "reruns flaml" leaks "" dev leaks report dev validation ""
  rehearse-gate "" rehearse-leaks "" on-code "" ablation "" release "" week6 "" week8 ""
  freeze-gate "" freeze-leaks freeze-gate freeze-clone freeze-leaks
  calibrate "" week11 "" rehearse-v2 "" dev-v2 ""
  freeze-gate-v2 "" freeze-leaks-v2 freeze-gate-v2 freeze-clone-v2 freeze-leaks-v2
)
model_steps=(memory checks pick probe runs case leaks dev validation rehearse-gate rehearse-leaks
             ablation freeze-gate freeze-leaks week6 week8 calibrate week11
             rehearse-v2 dev-v2 freeze-gate-v2 freeze-leaks-v2)  # the ones that need Ollama
# v2's freeze checks count at v2's freeze under their round's ids, given as V2_ROUND=<n> on the
# command line: round 1 failed on an image built from uncommitted code, and runs are never
# repeated, so each round takes new ids. Nothing else reads it.
v2_round=${V2_ROUND:-}
typeset -A state  # each step's outcome: ok, or why not: "failed: ...", "stopped: ...", "skipped: ..."
results=()  # negative results recorded for the gate, which judges them after the batch
current=""

log() { print -- "$(date '+%m-%d %H:%M:%S') $*"; }
notify() {  # title, message
  scripts/notify.sh "$1" "${2[1,230]}" || log "the notification didn't go out"
}
told=""
on_exit() {  # an end nobody was told about, such as the script itself failing
  [[ -n $told ]] || notify "Batch ended" "It ended during ${current:-its start}, with code $1."
  [[ -n $claimed ]] && "${cli[@]}" batch-claim --pid $$ --release
}
killed() {  # told at once; zsh then ends the script when the command it waits on ends
  told=1
  log "killed during $current"
  notify "Batch killed" "It was killed during ${current:-its start}. The command it was running goes on to its end, and then the batch stops."
  exit 143
}
trap 'on_exit $?' EXIT
trap killed TERM INT

# One batch at a time on the laptop, across every checkout: this batch's commands
# carry its process, so its claim lets them in, and no other checkout's harness runs till it ends.
claimed=""
export AGENTIC_ML_BATCH=$$
if ! "${cli[@]}" batch-claim --pid $$; then
  told=1
  log "not started: another checkout has the laptop"
  exit 1
fi
claimed=1

# What the batch runs beside, at its start and after each step: a difference is
# logged and told at once.
env_start=data/logs/environment-$$-start.json
uv run python -m agentic_ml.harness.environment snapshot > $env_start 2>/dev/null ||
  log "the environment's snapshot failed at the start"
environment_same() {  # after a step: flags what changed since the start
  local now=$(mktemp) said
  uv run python -m agentic_ml.harness.environment snapshot > $now 2>/dev/null
  if ! said=$(uv run python -m agentic_ml.harness.environment compare $env_start $now 2>&1); then
    log "the environment changed during the batch: ${said//$'\n'/; }"
    notify "Batch environment changed" "$said"
  fi
  rm -f $now
}

leave() {  # code, title, message
  told=1
  notify "$2" "$3"
  exit $1
}
pause_now() {
  log "PAUSED before $1: remove data/PAUSE, then run scripts/workbatch.sh $1"
  leave 4 "Batch paused" "Paused before $1. Remove data/PAUSE, then run scripts/workbatch.sh $1."
}
stop_if_paused() { [[ -e data/PAUSE ]] && pause_now $1; }
run() {  # a command, with its output in the log; $why is its last line
  local out=$(mktemp)
  # in the background, so a kill is handled at once: zsh holds a trap while a command runs in
  # front, but not while it waits for one
  { "$@" 2>&1 | tee $out; exit ${pipestatus[1]} } &
  wait $!
  local code=$?
  why=$(grep -v '^[[:space:]]*$' $out | tail -1)
  rm -f $out
  return $code
}
outcome() {  # step, outcome: logs it, and tells at once if the step failed or was stopped
  state[$1]=$2
  environment_same
  [[ $2 == ok ]] && return
  log "${(U)2%%:*} $1: ${2#*: }"
  if [[ $2 != skipped:* ]]; then
    local next="Steps that need it are skipped."
    (( ${steps[(i)$1]} < ${steps[(i)flaml]} && ${steps[(i)flaml]} <= last )) &&
      next+=" flaml, reruns and margin still run."
    notify "Batch step $1 ${2%%:*}" "${2#*: } $next"
  fi
}
ollama_up() {  # the server must answer, with the settings every run uses
  curl -sf -m 10 http://127.0.0.1:11434/api/version >/dev/null && return 0
  log "Ollama isn't answering: starting it with the runs' settings"
  OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 \
    OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 \
    nohup ollama serve >> data/logs/ollama-serve.log 2>&1 &
  for i in {1..30}; do
    curl -sf -m 5 http://127.0.0.1:11434/api/version >/dev/null && return 0
    sleep 2
  done
  return 1
}
dev_datasets() {
  uv run python -c 'from agentic_ml.data import registry
print(*sorted(d["did"] for d in registry.load_datasets("dev")))'
}
v1_runs() {  # step, datasets: v1 on each, 3 seeds, 2 passes, the second for harness stops
  local step=$1 result=ok pass seed i did code
  local datasets=(${@[2,-1]})
  for pass in 1 2; do
    again=()
    for seed in 0 1 2; do
      for i in {1..${#datasets}}; do
        did=${datasets[$(( (i - 1 + seed) % ${#datasets} + 1 ))]}
        stop_if_paused $step
        log "v1 on $did, seed $seed (pass $pass)"
        run $cli run --system v1 --dataset $did --seed $seed; code=$?
        case $code in
          0) ;;  # scored, or already final
          2) log "  failed, and recorded: the gate judges it (ADR 0052)" ;;
          3) again+=("$did seed $seed") ;;  # stopped for the harness: it runs again
          *) result="failed: v1 on $did, seed $seed: $why"; break 3 ;;
        esac
      done
    done
  done
  if [[ $result == ok ]] && (( ${#again} )); then
    result="failed: no final result after two passes for ${(j:, :)again}"
  fi
  outcome $step $result
}
v2_runs() {  # step, datasets: v2 on each, as v1_runs runs v1
  local step=$1 result=ok pass seed i did code
  local datasets=(${@[2,-1]})
  for pass in 1 2; do
    again=()
    for seed in 0 1 2; do
      for i in {1..${#datasets}}; do
        did=${datasets[$(( (i - 1 + seed) % ${#datasets} + 1 ))]}
        stop_if_paused $step
        log "v2 on $did, seed $seed (pass $pass)"
        run $cli run --system v2 --dataset $did --seed $seed; code=$?
        case $code in
          0) ;;  # scored, or already final
          2) log "  failed, and recorded: v2's dev pass needs none (ADR 0119)"
             result="failed: v2 on $did, seed $seed failed" ;;
          3) again+=("$did seed $seed") ;;  # stopped for the harness: it runs again
          *) result="failed: v2 on $did, seed $seed: $why"; break 3 ;;
        esac
      done
    done
  done
  if [[ $result == ok ]] && (( ${#again} )); then
    result="failed: no final result after two passes for ${(j:, :)again}"
  fi
  outcome $step $result
}
week_runs() {  # step, week: the week's runs, two passes, the second for harness stops
  local step=$1 week=$2 result=ok pass line code
  local said in_a_row=0
  broke=()
  if ! said=$($cli week-plan --week $week 2>&1); then
    state[$step]="failed: no plan for week $week: ${said##*$'\n'}"
    return
  fi
  local plan=("${(@f)said}")
  for pass in 1 2; do
    again=()
    for line in $plan; do
      local parts=(${=line})
      local system=${parts[1]} ablation=${parts[2]} did=${parts[3]} seed=${parts[4]}
      local extra=()
      [[ $ablation == - ]] || extra=(--ablation $ablation)
      stop_if_paused $step
      log "$system${extra:+ $ablation} on $did, seed $seed (pass $pass)"
      run $cli run --system $system $extra --dataset $did --seed $seed; code=$?
      case $code in
        0) in_a_row=0 ;;
        2) in_a_row=0; log "  failed, and recorded" ;;
        3) in_a_row=0; again+=("$system $ablation $did seed $seed") ;;
        *)  # reported, and the week goes on, unless every run breaks
          log "  broke: $why"
          (( pass == 2 )) && broke+=("$system $ablation $did seed $seed: $why")
          if (( ++in_a_row >= 3 )); then
            result="failed: 3 runs in a row broke, the last $system on $did, seed $seed: $why"
            break 2
          fi ;;
      esac
    done
  done
  (( ${#again} )) && results+=("week $week: no final result after two passes for ${(j:, :)again}")
  (( ${#broke} )) && results+=("week $week: broke on both passes: ${(j:; :)broke}")
  state[$step]=$result
}
registry_field() {  # what a registry file says, or nothing if it can't be read
  uv run python -c 'import json, sys
data = json.load(open(sys.argv[1]))
print(data["too_few_finished"] if "model-pick" in sys.argv[1] else data["measurements"][-1]["within"])' \
    "$1" 2>/dev/null
}

start=${steps[(i)${1:-memory}]}
last=${steps[(i)${2:-margin}]}
if (( start > ${#steps} || last > ${#steps} || last < start )); then
  print "there is no step range ${1:-memory} to ${2:-margin}; the steps are: $steps"
  told=1
  exit 1
fi
if (( start > ${steps[(i)flaml]} )); then  # FLAML's recorded result decides what follows it
  case $(registry_field registry/flaml-under-load.json) in
    True) state[flaml]=ok ;;
    False) state[flaml]="stopped: FLAML's spread is over the limit (ADR 0049)" ;;
    *) state[flaml]="failed: registry/flaml-under-load.json can't be read" ;;
  esac
fi
# Every run of the batch records the commit it started at, so a commit made while it runs can't
# split a version's records. A script that runs batches in a row sets it once.
if [[ -z $AGENTIC_ML_BATCH_COMMIT ]]; then
  AGENTIC_ML_BATCH_COMMIT=$(git rev-parse HEAD)
  [[ -z $(git status --porcelain -- src docker pyproject.toml uv.lock scripts) ]] ||
    AGENTIC_ML_BATCH_COMMIT+=-dirty
fi
export AGENTIC_ML_BATCH_COMMIT
log "batch: from ${steps[$start]} to ${steps[$last]}, at $(git rev-parse --short HEAD)$(git diff --quiet HEAD \
  -- src docker pyproject.toml uv.lock scripts || print ' (dirty)');" \
  "$(uv run python -c 'from agentic_ml.harness import host; print(host.load())')"

for step in ${steps[$start,$last]}; do
  current=$step
  blocked=""
  for need in ${=needs[$step]}; do
    [[ ${state[$need]:-ok} == ok ]] || { blocked=$need; break; }
  done
  if [[ -n $blocked ]]; then
    outcome $step "skipped: it needs $blocked, which ${${state[$blocked]%%:*}/skipped/was skipped}"
    continue
  fi
  stop_if_paused $step
  if (( ${model_steps[(Ie)$step]} )) && ! ollama_up; then
    outcome $step "failed: Ollama won't start"
    continue
  fi
  case $step in
    memory)
      log "memory-mode, on qwen3.5:4b"
      if run $cli memory-mode; then outcome memory ok; else outcome memory "failed: $why"; fi ;;
    checks)
      result=ok
      for pass in 1 2; do  # the second pass runs any check that stopped for the harness
        log "model-checks, pass $pass"
        run $cli model-checks; code=$?
        (( code == 4 )) && pause_now checks
        (( code != 0 )) && { result="failed: $why"; break; }
      done
      outcome checks $result ;;
    pick)
      log "pick-model"
      run $cli pick-model; code=$?
      if (( code == 3 )); then
        outcome pick "stopped: no candidate is fast enough (ADR 0050)."
      elif (( code != 0 )); then
        outcome pick "failed: $why"
      else
        case $(registry_field registry/model-pick.json) in
          False) outcome pick ok ;;
          True) outcome pick "stopped: the pick finished fewer than 2 of its 3 checks (ADR 0032)." ;;
          *) outcome pick "failed: registry/model-pick.json can't be read" ;;
        esac
      fi ;;
    probe)
      log "ollama-probe"
      if run $cli ollama-probe; then outcome probe ok; else outcome probe "failed: $why"; fi ;;
    runs)
      v1_runs runs 151 14 31 ;;  # the pilot's gate runs
    audit)
      log "verify-audit"
      run $cli verify-audit; code=$?
      case $code in
        0) outcome audit ok ;;
        2) outcome audit ok; results+=("verify-audit found problems") ;;
        *) outcome audit "failed: $why" ;;
      esac ;;
    replay)
      log "replay"
      run $cli replay; code=$?
      case $code in
        0) outcome replay ok ;;
        2) outcome replay ok; results+=("the replay didn't match") ;;
        *) outcome replay "failed: $why" ;;
      esac ;;
    case)
      log "phase2-case"
      if run $cli phase2-case; then outcome case ok; else outcome case "failed: $why"; fi ;;
    flaml)
      log "flaml-repeats"
      run $cli flaml-repeats; code=$?
      case $code in
        0) outcome flaml ok ;;
        2) outcome flaml "stopped: FLAML's spread is over the limit, so its reruns and the margin wait for a record (ADR 0049)." ;;
        4) pause_now flaml ;;
        *) outcome flaml "failed: $why" ;;
      esac ;;
    reruns)
      systems=(nollm)
      if [[ ${state[flaml]} == ok ]]; then
        systems=(flaml nollm)
      else
        log "FLAML's dev reruns wait: flaml ${state[flaml]}"
      fi
      result=ok
      for pass in 1 2; do  # the second pass runs any rerun that stopped for the harness
        log "dev-baselines --systems $systems, pass $pass"
        run $cli dev-baselines --systems $systems; code=$?
        (( code == 4 )) && pause_now reruns
        (( code != 0 )) && { result="failed: $why"; break; }
      done
      outcome reruns $result ;;
    margin)
      log "dev-results"
      if ! run $cli dev-results; then
        outcome margin "failed: $why"
      else
        log "margin"
        if run $cli margin --save; then outcome margin ok; else outcome margin "failed: $why"; fi
      fi ;;
    leaks)
      result=ok
      for pass in 1 2; do  # the second pass runs any case that stopped for the harness
        log "leak-suite, pass $pass"
        run $cli leak-suite; code=$?
        (( code == 4 )) && pause_now leaks
        (( code != 0 )) && { result="failed: $why"; break; }
      done
      outcome leaks $result ;;
    dev)
      datasets=(${=$(dev_datasets)})
      if (( ${#datasets} == 0 )); then
        outcome dev "failed: the dev datasets can't be read"
      else
        v1_runs dev $datasets
      fi ;;
    dev-v2)  # v2's dev pass on the frozen v1, scored without its dropped columns
      datasets=(${=$(dev_datasets)})
      if (( ${#datasets} == 0 )); then
        outcome dev-v2 "failed: the dev datasets can't be read"
      else
        v2_runs dev-v2 $datasets
      fi ;;
    report)
      log "v1-dev"
      if run $cli v1-dev; then outcome report ok; else outcome report "failed: $why"; fi ;;
    validation)
      result=ok
      for pass in 1 2; do  # the second pass runs any case that stopped for the harness
        log "leak-suite --suite validation, pass $pass"
        run $cli leak-suite --suite validation; code=$?
        (( code == 4 )) && pause_now validation
        (( code != 0 )) && { result="failed: $why"; break; }
      done
      outcome validation $result ;;
    rehearse-gate|rehearse-leaks)
      check=${${step#rehearse-}/leaks/leak-suite}
      id=rehearsal-1-$check-$(uv run python -c 'from agentic_ml.harness.versions import versioned
print(versioned("v1"))')
      log "freeze-check $check --rehearsal --id $id"
      run $cli freeze-check $check --rehearsal --id $id; code=$?
      case $code in
        0) outcome $step ok ;;
        2) outcome $step ok; results+=("the $check rehearsal failed: $why") ;;
        4) pause_now $step ;;
        *) outcome $step "failed: $why" ;;
      esac ;;
    on-code)
      log "build-sandbox, then rebuild v1's last dev pass on this version's code"
      # the runs' own system: a version that took an older one's runs has none
      last_pass=$(uv run python -c 'import json
from agentic_ml.paths import V1_DEV
last = json.loads(V1_DEV.read_text())["measurements"][-1]
shown = next(s for s in last["systems"] if s.startswith("v1"))
print((last.get("took_runs_of") or [shown])[-1])')
      if ! run $cli build-sandbox; then
        outcome on-code "failed: the image didn't build: $why"
      else
        run $cli rebuild --system $last_pass --on-current-code; code=$?
        case $code in
          0) outcome on-code ok ;;
          2) outcome on-code ok; results+=("$last_pass's runs didn't all replay exactly on this code") ;;
          *) outcome on-code "failed: $why" ;;
        esac
      fi ;;
    ablation)
      id=ablation-1-no-feedback-$(uv run python -c 'from agentic_ml.harness.versions import versioned
print(versioned("v1"))')
      log "ablation-check --ablation no-feedback --id $id"
      run $cli ablation-check --ablation no-feedback --id $id; code=$?
      case $code in
        0) outcome ablation ok ;;
        2) outcome ablation ok; results+=("the no-feedback check failed: $why") ;;
        4) pause_now ablation ;;
        *) outcome ablation "failed: $why" ;;
      esac ;;
    release)
      if [[ -z $RELEASE ]]; then
        outcome release "failed: RELEASE isn't set to \"<system> <commit>\""
      else
        log "release-rebuild.sh $RELEASE"
        run zsh scripts/release-rebuild.sh ${=RELEASE}; code=$?
        case $code in
          0) outcome release ok ;;
          2) outcome release ok; results+=("the release rebuild of $RELEASE didn't match") ;;
          *) outcome release "failed: $why" ;;
        esac
      fi ;;
    freeze-gate|freeze-leaks)  # they count at the freeze
      check=${${step#freeze-}/leaks/leak-suite}
      id=freeze-1-$check-$(uv run python -c 'from agentic_ml.harness.versions import versioned
print(versioned("v1"))')
      log "freeze-check $check --id $id"
      run $cli freeze-check $check --id $id; code=$?
      case $code in
        0) outcome $step ok ;;
        4) pause_now $step ;;
        *) outcome $step "failed: $why" ;;
      esac ;;
    freeze-clone)
      log "clone-test.sh, then freeze-check clone"
      run zsh scripts/clone-test.sh; code=$?
      if (( code != 0 )); then outcome freeze-clone "failed: the clone test: $why"
      elif run $cli freeze-check clone; then outcome freeze-clone ok
      else outcome freeze-clone "failed: $why"; fi ;;
    freeze-gate-v2|freeze-leaks-v2|freeze-clone-v2)
      if [[ $v2_round != <-> ]]; then
        outcome $step "failed: no round: run it as V2_ROUND=<n> scripts/workbatch.sh ... (ADR 0122)"
        continue
      fi ;|
    freeze-gate-v2|freeze-leaks-v2)  # v2's, which count at v2's freeze
      check=${${${step#freeze-}%-v2}/leaks/leak-suite}
      id=freeze-$v2_round-$check-v2
      log "freeze-check $check --system v2 --id $id"
      run $cli freeze-check $check --system v2 --id $id; code=$?
      case $code in
        0) outcome $step ok ;;
        4) pause_now $step ;;
        *) outcome $step "failed: $why" ;;
      esac ;;
    freeze-clone-v2)
      id=freeze-$v2_round-clone-v2
      log "clone-test.sh v2, then freeze-check clone --system v2 --id $id"
      run zsh scripts/clone-test.sh v2; code=$?
      if (( code != 0 )); then outcome freeze-clone-v2 "failed: the clone test: $why"
      elif run $cli freeze-check clone --system v2 --id $id; then outcome freeze-clone-v2 ok
      else outcome freeze-clone-v2 "failed: $why"; fi ;;
    week6)
      week_runs week6 6
      if [[ ${state[week6]} == ok ]]; then
        v1=$(uv run python -c 'from agentic_ml.harness.versions import versioned
print(versioned("v1"))')
        log "leak-suite --suite benchmark"
        if ! run $cli leak-suite --suite benchmark; then
          outcome week6 "failed: the benchmark leak suite: $why"
        elif ! run $cli results-table --roles benchmark; then
          outcome week6 "failed: the results table: $why"
        else
          run $cli criteria --role benchmark --system $v1 --baselines flaml.v3 lgbm logreg \
            --leak-suite benchmark --leak-system $v1; code=$?
          if (( code == 0 || code == 2 )); then outcome week6 ok; else outcome week6 "failed: criteria: $why"; fi
        fi
      else
        outcome week6 "${state[week6]}"
      fi ;;
    week8)
      week_runs week8 8
      if [[ ${state[week8]} == ok ]]; then
        if run $cli results-table --roles benchmark; then outcome week8 ok
        else outcome week8 "failed: the results table: $why"; fi
      else
        outcome week8 "${state[week8]}"
      fi ;;
    calibrate)  # v2's checkout: the pairs' dev calibration, on the frozen v1
      if run $cli pair-stage --stage calibrate; then outcome calibrate ok
      else outcome calibrate "failed: $why"; fi ;;
    rehearse-v2)  # v2's checkout: the pairs and v2's dev pass, as rehearsals
      v1=$(uv run python -c 'from agentic_ml.harness.versions import versioned
print(versioned("v1"))')
      log "pair-stage --stage rehearse --id rehearsal-1-pairs-$v1"
      run $cli pair-stage --stage rehearse --id rehearsal-1-pairs-$v1; code=$?
      if (( code == 4 )); then pause_now rehearse-v2
      elif (( code != 0 )); then outcome rehearse-v2 "failed: the pairs: $why"
      else
        log "dev-rehearsal --id rehearsal-1-dev-v2-on-$v1"
        run $cli dev-rehearsal --id rehearsal-1-dev-v2-on-$v1; code=$?
        case $code in
          0) outcome rehearse-v2 ok ;;
          4) pause_now rehearse-v2 ;;
          *) outcome rehearse-v2 "failed: the dev pass: $why" ;;
        esac
      fi ;;
    week11)  # v2's checkout, under v2's record: its pass, its leak suite, then the pairs
      week_runs week11 11
      if [[ ${state[week11]} == ok ]]; then
        log "leak-suite --suite benchmark --systems v2"
        run $cli leak-suite --suite benchmark --systems v2; code=$?
        (( code == 4 )) && pause_now week11
        if (( code != 0 )); then
          outcome week11 "failed: v2's benchmark leak suite: $why"
        elif ! { run $cli pair-stage --stage week11; code=$?; (( code == 0 )) } then
          (( code == 4 )) && pause_now week11
          outcome week11 "failed: the pairs: $why"
        elif ! run $cli results-table --roles benchmark; then
          outcome week11 "failed: the results table: $why"
        elif run $cli v2-criteria --role benchmark; then outcome week11 ok
        else outcome week11 "failed: v2's criteria: $why"; fi
      else
        outcome week11 "${state[week11]}"
      fi ;;
  esac
done
current=""

bad=()
for step in ${steps[$start,$last]}; do
  [[ ${state[$step]} == ok ]] || bad+=($step)
done
checked=${results:+ To check for the gate: ${(j:; :)results}.}
if (( ${#bad} == 0 )); then
  log "DONE: every step ran.$checked"
  leave 0 "Batch finished" "Every step ran.$checked"
fi
first=""
for step in $bad; do  # the first step that failed or was stopped, not one skipped for it
  [[ ${state[$step]} == skipped:* ]] || { first=$step; break; }
done
first=${first:-${bad[1]}}
log "STOPPED: ${#bad} steps didn't run to the end:"
for step in $bad; do log "  $step ${state[$step]}"; done
ran=()
for step in ${steps[$start,$last]}; do [[ ${state[$step]} == ok ]] && ran+=($step); done
leave 3 "Batch stopped" "$first ${state[$first]} Ran: ${(j:, :)ran:-none}.$checked"
