#!/bin/zsh
# A clone of the work about to be committed, for the quick check: <repo> cloned
# at its HEAD into <dest>, then every file that differs from HEAD, staged or not, and every new
# file git would add, copied as they are on disk, and the files deleted since removed. Against
# HEAD, not the index, so nothing staged is ever left out. tests/test_clone_work.py checks it.
#
#   scripts/clone-work.sh <repo> <dest>
#
# Prints how many files it took. Exit code 0, or 1 if it couldn't make the clone.
repo="${1:A}" dest="$2"
[[ -n $repo && -n $dest ]] || { print -u2 "usage: clone-work.sh <repo> <dest>"; exit 1; }
git clone -q "$repo" "$dest" || exit 1
dest="${dest:A}"
cd "$repo" || exit 1
changed=("${(@f)$(git diff --name-only --diff-filter=d HEAD; git ls-files --others --exclude-standard)}")
deleted=("${(@f)$(git diff --name-only --diff-filter=D HEAD)}")
changed=(${changed:#})
deleted=(${deleted:#})
for name in $changed; do
  [[ -f $name ]] || continue
  mkdir -p "$dest/${name:h}" && cp -p "$name" "$dest/$name" || exit 1
done
for name in $deleted; do rm -f "$dest/$name"; done
print "the clone takes ${#changed} changed or new files and ${#deleted} deletions from the working tree"
