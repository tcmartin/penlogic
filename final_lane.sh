#!/bin/bash
# Wait for the teacher to finish, then build and score the listed side-table modes (one lane = one CPU thread).
while systemctl --user is-active -q distill-teacher; do sleep 30; done
exec /home/trevor/Projects/Research/nonneural-lm/distill/build_eval.sh final 22 "$@"
