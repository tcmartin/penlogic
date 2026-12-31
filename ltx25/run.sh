#!/bin/bash
# run.sh NAME command... : runs under the resource limits Trevor set, logs to $D/logs/NAME.log, notifies on exit
D=/srv/ai/projects/nonneural-visual/ltx25; mkdir -p $D/logs
name=$1; shift
systemd-run --user -p MemoryMax=8G -p MemorySwapMax=2G -p OOMScoreAdjust=800 -p Nice=15 --collect --unit=ltx25-$name-$$ \
  -E OMP_NUM_THREADS=2 -E MKL_NUM_THREADS=2 -E OPENBLAS_NUM_THREADS=2 -E CUDA_VISIBLE_DEVICES= \
  /bin/bash -c "cd /home/trevor/Projects/Research/nonneural-visual/ltx25 && $* > $D/logs/$name.log 2>&1; echo EXIT=\$? >> $D/logs/$name.log"
