#!/bin/bash
# Round-6 prior counts per source, dev AUC of combinations, CoNaLa one-liner index, retrieval index.
cd "$(dirname "$0")"
D=data/corpus6
python3.12 -u mined_prior.py build_docs $D/docs.jsonl $D/counts_csn.pkl codesearchnet
python3.12 -u mined_prior.py build_docs $D/docs.jsonl $D/counts_conala.pkl conala
python3.12 -u mined_prior.py build_docs $D/docs.jsonl $D/counts_pydocs.pkl pydocs
python3.12 -u mined_prior.py build_docs $D/docs.jsonl $D/counts_contest.pkl apps,codecontests
M=data/mined4/prior_counts.pkl
python3.12 -u mined_prior.py eval "$M:0.02" 0
for c in csn:0.01 csn:0.02 conala:0.05 conala:0.2 pydocs:0.2 pydocs:0.5 contest:0.02 contest:0.1; do
  s=${c%%:*}; w=${c##*:}
  python3.12 -u mined_prior.py eval "$M:0.02+$D/counts_$s.pkl:$w" 0
done
.venv/bin/python -I -u conala_retrieve.py build $D/conala_index.pkl
echo finished
