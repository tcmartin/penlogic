#!/bin/bash
# One CPU lane: run lines of queue.txt in order (each a shell command), skipping ones already in queue.done.
Q=${1:-/home/trevor/Projects/Research/nonneural-lm/distill/queue.txt}
DONE=$Q.done
touch $DONE
while true; do
  line=$(grep -v -x -F -f $DONE $Q 2>/dev/null | grep -v '^#' | grep -v '^$' | head -1)
  if [ -z "$line" ]; then sleep 30; continue; fi
  echo "$(date -Is) start: $line"
  bash -c "$line"
  echo "$(date -Is) done rc=$?: $line"
  echo "$line" >> $DONE
done
