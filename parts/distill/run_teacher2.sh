#!/bin/bash
# One teacher job (resumable by chunk): TOK=<tokens.u32> OUT=<dir> SUBSET=<subset.u32> [WINLIST=<file>] [CH=64] [MAXWIN] [DEADLINE]
# Picks the largest configuration that fits beside Glimmer; gpu_run.sh checks NEED + 1024 MB free before starting;
# teacher.py aborts itself if its footprint exceeds the declared need.
export CH=${CH:-64} CUBLAS_WORKSPACE_CONFIG=:16:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
DEADLINE=${DEADLINE:-$(( $(date +%s) + 86400 ))}
big_ok=1; NS=362
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ $big_ok = 1 ] && [ "$free" -ge $((460 + 1024)) ]; then NEED=460 B=2 GROUP=4; else NEED=$NS B=1 GROUP=2; fi
  [ "$CH" = 1 ] && B=1
  if [ "$free" -lt $((NEED + 1024)) ]; then sleep 30; continue; fi
  echo "job $(basename $OUT) config NEED=$NEED B=$B GROUP=$GROUP free=$free $(date -Is)"
  MAXMB=$NEED GROUP=$GROUP timeout $(( DEADLINE - $(date +%s) )) /home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh $NEED --self-guarded distill-teacher --distill "collect Qwen3.5-0.8B top-16 next-token probs on training text $(basename $TOK) (windows ${WINLIST:+from $(basename $WINLIST)}) for soft-target byte n-gram tables" /srv/ai/venvs/pytorch/bin/python /home/trevor/Projects/Research/nonneural-lm/distill/teacher.py $TOK $SUBSET $OUT ${MAXWIN:-0} $B
  rc=$?
  echo "job $(basename $OUT) exit=$rc $(date -Is)"
  if [ $rc = 3 ] && [ $B = 2 ]; then big_ok=0; continue; fi
  if [ $rc = 3 ]; then NS=$((NS + 15)); [ $NS -le 400 ] || exit 3; continue; fi
  if [ $rc = 75 ]; then continue; fi
  if [ $rc != 0 ]; then echo "job $(basename $OUT): failed (rc=$rc, usually CUDA out of memory when another job grew); retry in 10 min"; sleep 600; continue; fi
  exit $rc
done
