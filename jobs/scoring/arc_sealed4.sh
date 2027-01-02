#!/bin/sh
B=/home/trevor/Projects/Research/penlogic/blind
cd /home/trevor/Projects/Research/nonneural-lm/jobs/scoring/arc-f4
for s in 1 2; do
  [ $s = 1 ] && N=400 || N=120
  systemd-run --user --unit=arc$s-sealed-freeze4 --collect --wait -q -p MemoryMax=4G -p MemorySwapMax=0 -p OOMScoreAdjust=800 -p Nice=15 --working-directory=$PWD \
    python3 -S arc_eval.py score /srv/ai/sealed/arc/arc$s-evaluation $N $B/arc$s-eval-freeze4.jsonl --workers 2 --budget 20
  echo "arc$s exit=$?"
  journalctl --user -u arc$s-sealed-freeze4 --no-pager | tail -6
done
