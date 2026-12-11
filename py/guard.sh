#!/bin/bash
# usage: guard.sh LOGFILE command args...
# Runs the command at low priority and kills it if the machine runs short of
# memory (MemAvailable < MIN_MB) or swap use grows past MAX_SWAP_MB.
MIN_MB=${MIN_MB:-2500}
MAX_SWAP_MB=${MAX_SWAP_MB:-1500}
log=$1; shift
nice -n 10 "$@" >> "$log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  swap=$(awk '/SwapTotal/ {t=$2} /SwapFree/ {f=$2} END {print int((t-f)/1024)}' /proc/meminfo)
  if [ "$avail" -lt "$MIN_MB" ] || [ "$swap" -gt "$MAX_SWAP_MB" ]; then
    echo "guard: killing $pid (MemAvailable ${avail} MB, swap ${swap} MB)" >> "$log"
    kill $pid; sleep 5; kill -9 $pid 2>/dev/null
    exit 99
  fi
  sleep 5
done
wait $pid
