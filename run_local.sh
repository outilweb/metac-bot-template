#!/bin/bash
# Runs the tournament bot once on a Mac. Started by launchd 8 times a day
# (see "Running on a Mac" in README.md), instead of GitHub Actions.
#
# Built to never slow the Mac down:
#   - launchd starts it at the lowest priority (Nice 20, background process);
#   - the heavy work (the AI model) runs on OpenRouter's servers, the Mac only
#     sends requests and waits;
#   - the run is skipped when the Mac is short of memory.
# If the Mac is asleep at a scheduled time, launchd runs it once on wake.
set -u
cd "$(dirname "$0")" || exit 1

LOG="bot.log"
MIN_FREE_MEMORY_PERCENT=15
UV="$HOME/Library/Python/3.11/bin/uv"

log() { echo "$(date -u '+%Y-%m-%d %H:%M:%S') UTC - $*" >> "$LOG"; }

# Keep the log small: above 5 MB, keep only the last 2 MB.
if [ -f "$LOG" ] && [ "$(stat -f%z "$LOG")" -gt 5000000 ]; then
  tail -c 2000000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi

free=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%", "", $2); print $2}')
if [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_MEMORY_PERCENT" ]; then
  log "Skipped: only ${free}% memory free (needs ${MIN_FREE_MEMORY_PERCENT}%)."
  exit 0
fi
log "Run start (${free:-?}% memory free)."

# Get the latest code; reinstall packages only if the lock file changed.
lock_before=$(md5 -q uv.lock 2>/dev/null)
git pull --ff-only -q >> "$LOG" 2>&1 || log "git pull failed, running the current code."
if [ "$(md5 -q uv.lock 2>/dev/null)" != "$lock_before" ] && [ -x "$UV" ]; then
  "$UV" sync --locked -q >> "$LOG" 2>&1 || log "uv sync failed."
fi

# Runs a Python script with CPU time and peak memory measured; prints them.
timed() {
  /usr/bin/time -l -o .run_stats .venv/bin/python "$@" >> "$LOG" 2>&1
  local code=$?
  awk '/ real /{r=$1; u=$3; s=$5} /maximum resident set size/{m=int($1/1048576)} END{printf "%ss elapsed, %.1fs CPU, %d MB peak memory", r, u+s, m}' .run_stats 2>/dev/null
  return $code
}

# Step 1 (about 1 s of CPU): market questions with the statistical model, and
# a check of whether the LLM bot has anything to do (see quick_run.py).
stats=$(timed quick_run.py)
code=$?
log "Quick step end (exit code $code; $stats)."
if [ "$code" -eq 0 ]; then
  exit 0  # nothing for the LLM bot: main.py (13 s of CPU just to start) is skipped
fi

# Step 2: the LLM bot, for new questions that fit today's free budget.
stats=$(timed main.py)
code=$?
log "Run end (exit code $code; $stats)."
