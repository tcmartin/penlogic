#!/bin/bash
# Round-4 tables from the full mined corpus (rounds 3 and 4), deduplicated by normalised body.
cd "$(dirname "$0")"
python3.12 - <<'PY'
import json
seen = set(); n = sc = 0
with open('data/mined4/pairs.jsonl', 'w') as fh:
    for p in ['data/mined/pairs.jsonl', 'data/mined/pairs3.jsonl', 'data/mined/pairs4.jsonl']:
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r['body_hash'] in seen:
                continue
            seen.add(r['body_hash']); fh.write(json.dumps(r) + '\n'); n += 1; sc += r['self_contained']
print('pairs', n, 'self-contained', sc)
PY
python3.12 -u mined_retrieve.py index data/mined4/pairs.jsonl data/mined4/index.pkl
python3.12 -u mined_prior.py build data/mined4/pairs.jsonl data/mined4/prior_counts.pkl
python3.12 -u mined_prior.py eval data/mined4/prior_counts.pkl 0,0.01,0.02,0.05
python3.12 -u codelm.py build data/mined4/pairs.jsonl data/mined4/codelm.pkl
python3.12 -u align.py train data/mined4/pairs.jsonl data/mined4/align.pkl --iters 4
echo finished
