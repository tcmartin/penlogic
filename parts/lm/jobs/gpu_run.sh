#!/bin/bash
# Usage: gpu_run.sh NEED_MB command...                      our own code-only system (lookups, tables, learning)
#        gpu_run.sh NEED_MB --probe "question" command...     running a neural model to answer a specific question
#                                                            about what its weights do (activations, ablations)
#        gpu_run.sh NEED_MB --distill "purpose" command...    running a model on TRAINING text to collect its predictions
#                                                            as training data (Trevor approved Dec 31); never on eval text
# Never for benchmarking neural models: use their published benchmark numbers instead.
#        gpu_run.sh NEED_MB --self-guarded NAME [--distill ...] command...
#                                                            only for jobs that cap their own memory at NEED_MB and
#                                                            pause or stop themselves under pressure: NAME is gpud or
#                                                            distill-teacher. Their spare margin is 600 MB, not 1024
#                                                            (Trevor approved Jan 1, 2027, from measured peaks: gpud
#                                                            524 MB, teacher 438 MB, together about 707 MB left free).
# Waits until Glimmer is healthy and NEED_MB + 1024 MB is free (about 1.8 GB beside Glimmer). Never stops Glimmer.
need=$1; shift
margin=1024
if [ "$1" = "--self-guarded" ]; then
  case "$2" in
    gpud|distill-teacher) margin=600; shift 2 ;;
    *) echo "gpu_run: --self-guarded is only for gpud or distill-teacher" >&2; exit 64 ;;
  esac
fi
LOG=/home/trevor/Projects/Research/nonneural-lm/jobs/probe_log.tsv
if [ "$1" = "--probe" ]; then
  q=$2; shift 2
  [ -n "$q" ] || { echo "gpu_run: --probe needs the question being tested" >&2; exit 64; }
  printf '%s\t%s\t%s\n' "$(date -Is)" "$q" "$*" >> "$LOG"
elif [ "$1" = "--distill" ]; then
  q=$2; shift 2
  [ -n "$q" ] || { echo "gpu_run: --distill needs the purpose and the training text used" >&2; exit 64; }
  printf '%s\tDISTILL: %s\t%s\n' "$(date -Is)" "$q" "$*" >> "$LOG"
elif printf '%s ' "$@" | grep -qiE 'qwen|whisper|nemotron|z-?image|ltx|diffusers|transformers|vllm|llama-server|gguf|baseline|bench'; then
  echo "gpu_run.sh: refused. Running a neural model needs --probe \"what this tests about the weights\" or --distill \"purpose\"; benchmarks use published numbers." >&2; exit 77
fi
# Reservations: jobs that started in the last 120 s may not have allocated their memory yet, so
# their declared NEED_MB is subtracted from the free reading. The check and the reservation happen
# under one lock, so two jobs can no longer both see the same free memory and start together.
RES=/home/trevor/Projects/Research/nonneural-lm/jobs/gpu-reservations
mkdir -p "$RES"
for i in $(seq 720); do
  exec 9>"$RES/.lock"; flock 9
  now=$(date +%s); pending=0
  for f in "$RES"/*; do
    [ -f "$f" ] || continue
    read -r fneed fstart < "$f"
    if ! kill -0 "$(basename "$f")" 2>/dev/null || [ $((now - fstart)) -gt 120 ]; then rm -f "$f"; continue; fi
    pending=$((pending + fneed))
  done
  healthy=$(curl -s -m 3 127.0.0.1:18031/health | grep -c '"ok"')
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  avail=$((free - pending))
  if [ "$healthy" = 1 ] && [ "$avail" -ge $((need + margin)) ]; then
    echo "$need $now" > "$RES/$$"; flock -u 9; exec 9>&-; exec "$@"
  fi
  flock -u 9; exec 9>&-
  [ $((i % 30)) = 1 ] && echo "gpu_run: waiting (glimmer healthy=$healthy, free=${free} MB, reserved by starting jobs=${pending} MB, need=$((need + margin)) MB)" >&2
  sleep 10
done
echo "gpu_run: gave up after 2 hours" >&2; exit 75
