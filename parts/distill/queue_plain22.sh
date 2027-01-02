#!/bin/bash
while systemctl --user is-active -q distill-queue; do sleep 30; done
for n in 8m 30m; do
  /home/trevor/Projects/Research/nonneural-lm/distill/target/release/softtab plain /srv/ai/projects/nonneural-lm-data/distill/side/plain${n}_b22.bin 22 /srv/ai/projects/nonneural-lm-data/distill/x${n}.txt 2>> /srv/ai/projects/nonneural-lm-data/distill/side/build.log && /home/trevor/Projects/Research/nonneural-lm/distill/score.sh plain${n}_b22 bytes4 /srv/ai/projects/nonneural-lm-data/distill/side/plain${n}_b22.bin
done
