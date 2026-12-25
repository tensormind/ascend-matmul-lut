#!/bin/bash
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
for attempt in $(seq 1 50); do
  echo "=== VALIDATE ATTEMPT $attempt $(date) ===" >> validate2_loop.log
  $PYTHON validate2.py >> validate2_loop.log 2>&1
  sleep 2
  n=$(ls val2/shape_*.json 2>/dev/null | wc -l)
  echo "attempt $attempt done files=$n" >> validate2_loop.log
  if [ "$n" -ge 1200 ]; then
    echo "VALIDATION LOOP COMPLETE" >> validate2_loop.log
    break
  fi
done
