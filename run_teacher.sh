#!/bin/bash
# Detached teacher run (resumable by chunk) until DEADLINE (epoch seconds). Picks the larger configuration
# (2 windows per batch, 4-head groups) when the GPU has room for it, else the small one. gpu_run.sh still
# checks NEED + 1024 MB free before starting; teacher.py aborts itself if its footprint exceeds MAXMB.
D=/srv/ai/projects/nonneural-lm-data/distill
export CH=${CH:-64} CUBLAS_WORKSPACE_CONFIG=:16:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
big_ok=1; huge_ok=1
NS=362          # small configuration's GPU need; raised if the self-guard trips
while [ "$(date +%s)" -lt "${DEADLINE:-0}" ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ $huge_ok = 1 ] && [ "$free" -ge $((560 + 1024)) ]; then NEED=560 B=4 GROUP=4
  elif [ $big_ok = 1 ] && [ "$free" -ge $((460 + 1024)) ]; then NEED=460 B=2 GROUP=4
  else NEED=$NS B=1 GROUP=2; fi
  if [ "$free" -lt $((NEED + 1024)) ]; then sleep 30; continue; fi
  echo "config NEED=$NEED B=$B GROUP=$GROUP free=$free $(date -Is)"
  MAXMB=$NEED GROUP=$GROUP timeout $(( ${DEADLINE:-0} - $(date +%s) )) /home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh $NEED --distill "collect Qwen3.5-0.8B top-16 next-token probs on enwiki training text (first 120 MB of more3.txt, up to ${MAXWIN:-6144}x1024 tokens) for soft-target byte n-gram tables" /srv/ai/venvs/pytorch/bin/python /home/trevor/Projects/Research/nonneural-lm/distill/teacher.py $D/x120m.u32 $D/subset64k.u32 $D/x120m_teacher ${MAXWIN:-6144} $B
  rc=$?
  echo "teacher exit=$rc $(date -Is)"
  if [ $rc = 3 ] && [ $B = 4 ]; then huge_ok=0; continue; fi
  if [ $rc = 3 ] && [ $B = 2 ]; then big_ok=0; continue; fi     # big config over its footprint: use the small one
  if [ $rc = 3 ]; then NS=$((NS + 15)); [ $NS -le 400 ] || break; continue; fi   # small config over its need: declare more
  if [ $rc = 75 ]; then continue; fi                                  # gpu_run gave up waiting: try again
  break
done
