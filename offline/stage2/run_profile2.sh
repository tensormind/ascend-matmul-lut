#!/bin/bash
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
# 12 batches of 100 shapes
for b in $(seq 0 11); do
  lo=$((b*100)); hi=$((lo+100))
  echo "=== BATCH $b [$lo,$hi) $(date) ===" >> profile_batches.log
  $PYTHON profile_batch.py $lo $hi >> profile_batches.log 2>&1
  rc=$?
  echo "batch $b rc=$rc $(date)" >> profile_batches.log
  if [ $rc -ne 0 ]; then
    echo "BATCH $b FAILED rc=$rc" >> profile_batches.log
    exit $rc
  fi
done
echo "ALL PROFILE BATCHES COMPLETE" >> profile_batches.log
