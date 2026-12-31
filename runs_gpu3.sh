#!/bin/bash
# Session 3: filter-bank scoring on the GPU (pure matrix arithmetic), Qwen3.5-0.8B zero-shot on
# Imagenette and as a judge of generated images, and the VAE diagnostic decode of our latents.
cd /home/trevor/Projects/Research/nonneural-visual
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
cat > /tmp/claude-1001/s/092890535642/scratchpad/session3.sh <<'EOF'
cd /home/trevor/Projects/Research/nonneural-visual
PY=/srv/ai/projects/nonneural-visual/.venv312/bin/python
(cd generate && timeout 90 $PY vae_decode_ours.py > vae_decode_ours.log 2>&1)
(cd understand && timeout 200 $PY eval_banks.py qwen35_08b real,radial,flat_dct,dct_gain,same_gram,random,radial_norot,int4 > eval_banks.log 2>&1)
(cd understand && timeout 120 $PY vlm_judge.py gen zimage_ref ours_gen ours_gen_vae > vlm_gen.log 2>&1)
(cd understand && timeout 180 $PY vlm_judge.py imagenette 2000 > vlm_imagenette.log 2>&1)
EOF
./gpu_session.sh 620 runs_gpu3_inner.log bash /tmp/claude-1001/s/092890535642/scratchpad/session3.sh
echo SESSION3_DONE
