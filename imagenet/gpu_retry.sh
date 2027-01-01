#!/bin/bash
# gpu_retry.sh NEED_MB command...  : gpu_run.sh gives up after 2 hours of waiting (exit 75); try again until it runs.
while true; do
  /home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh "$@"; rc=$?
  [ $rc = 75 ] || exit $rc
done
