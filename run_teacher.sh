#!/bin/bash
# Detached teacher run (resumable by chunk); retries gpu_run's wait until DEADLINE (epoch seconds).
# Log: $D/teacher_x120m.log / .err
D=/srv/ai/projects/nonneural-lm-data/distill
export CH=${CH:-256} MAXMB=${MAXMB:-408} CUBLAS_WORKSPACE_CONFIG=:16:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
while [ "$(date +%s)" -lt "${DEADLINE:-0}" ]; do
  timeout $(( ${DEADLINE:-0} - $(date +%s) )) /home/trevor/Projects/Research/nonneural-lm/jobs/gpu_run.sh ${NEED:-400} --distill "collect Qwen3.5-0.8B top-16 next-token probs on enwiki training text (first 120 MB of more3.txt, up to ${MAXWIN:-6144}x1024 tokens) for soft-target byte n-gram tables" /srv/ai/venvs/pytorch/bin/python /home/trevor/Projects/Research/nonneural-lm/distill/teacher.py $D/x120m.u32 $D/subset64k.u32 $D/x120m_teacher ${MAXWIN:-6144} 1
  rc=$?
  echo "teacher exit=$rc $(date -Is)"
  [ $rc = 75 ] || break            # 75: gpu_run gave up waiting; anything else (done, deadline, abort) ends the loop
done
