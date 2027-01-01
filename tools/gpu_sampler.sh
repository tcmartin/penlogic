#!/bin/bash
# Card memory per process every 0.5 s (pid, MB) plus free MB, until killed: evidence for the gpu_run margin.
OUT=${1:-/home/trevor/Projects/Research/nonneural-gpu/results/gpu_samples.tsv}
while true; do
  t=$(date +%s.%N)
  free=$(nvidia-smi --query-gpu=memory.free,memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ';')
  printf '%s\t%s\t%s\n' "$t" "$free" "$apps" >> "$OUT"
  sleep 0.5
done
