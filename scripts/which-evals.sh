#!/bin/zsh
# The checks a change must pass (docs/evals.md): the paths changed in the git
# repository of the current folder, through `agentic-ml which-evals`.
#
#   scripts/which-evals.sh              the working tree's changes, staged or not, and new files
#   scripts/which-evals.sh BASE [HEAD]  the paths changed from BASE to HEAD (HEAD by default)
#
# Exit codes: 0 printed the checks; 1 git couldn't list the changes.
repo="${0:A:h:h}"
unset VIRTUAL_ENV
if (( $# )); then
  paths=$(git diff --name-only "$1" "${2:-HEAD}") || exit 1
else
  paths=$( { git diff --name-only HEAD && git ls-files --others --exclude-standard; } ) || exit 1
fi
print -r -- "$paths" | uv run -q --project "$repo" agentic-ml which-evals
