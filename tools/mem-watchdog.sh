#!/bin/bash
# GB10 freezes instead of OOM-killing. If MemAvailable < 4 GiB for 3 s, restart the running model container.
# CONTAINER may list several names (e.g. "qwen4"): the first one that is running is restarted.
NAMES=${CONTAINER:-qwen4}; low=0  # space-separated container names
while true; do
  a=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)
  if [ "$a" -lt 4096 ]; then low=$((low+1)); else low=0; fi
  if [ $low -ge 3 ]; then
    for C in $NAMES; do
      if docker inspect -f "{{.State.Running}}" $C 2>/dev/null | grep -q true; then
        logger -t mem-watchdog "MemAvailable=${a} MiB: docker restart $C"; docker restart -t 5 $C >/dev/null 2>&1; break
      fi
    done
    low=0; sleep 60
  fi
  sleep 1
done
