#!/bin/zsh
# A desktop notification from the batch: scripts/notify.sh <title> <message>.
# macOS's through osascript, Linux's through notify-send where it exists, else a line on stderr.
# The text goes in as arguments, never into the script, so any quotes in it are safe.
title=${1:?a title} message=${2:?a message}
if (( $+commands[osascript] )); then
  osascript - "$title" "$message" <<'EOF'
on run argv
  display notification (item 2 of argv) with title (item 1 of argv)
end run
EOF
elif (( $+commands[notify-send] )); then
  notify-send -- "$title" "$message"
else
  print -u2 -- "$title: $message"
fi
