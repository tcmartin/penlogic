#!/bin/bash
# Sequential job queue: one heavy process at a time. Each line of $D/queue.txt is "NAME command"; done lines move to queue.done.
D=/srv/ai/projects/nonneural-visual/ltx25; PY=/home/trevor/Projects/distributed-video-pipeline/.venv/bin/python
cd /home/trevor/Projects/Research/nonneural-visual/ltx25
while true; do
  line=$(head -1 $D/queue.txt 2>/dev/null)
  if [ -z "$line" ]; then sleep 20; continue; fi
  sed -i 1d $D/queue.txt
  name=${line%% *}; cmd=${line#* }
  echo "$(date -Is) START $name" >> $D/queue.done
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= bash -c "${cmd//PY/$PY}" > $D/logs/$name.log 2>&1
  echo "$(date -Is) END $name exit=$?" >> $D/queue.done
done
