#!/bin/bash
cd /home/trevor/Projects/Research/nonneural-visual
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
(cd video && ../gpu_session.sh 480 ltx_gpu.log $PY ltx_pairs.py gpu)
(cd generate && ../gpu_session.sh 600 gen_ref.log $PY gen_ref.py 512)
