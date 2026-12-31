#!/bin/bash
cd /home/trevor/Projects/Research/nonneural-visual/generate
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
for t in 1 2 3; do
  n=$(python3 -c "import json;print(len(json.load(open('/srv/ai/projects/nonneural-visual/zimage_ref/meta.json'))))" 2>/dev/null || echo 0)
  echo "attempt $t: $n images so far"
  [ "$n" -ge 144 ] && break
  ../gpu_session.sh 600 gen_ref_$t.log $PY gen_ref.py 512
done
echo ALL_DONE
