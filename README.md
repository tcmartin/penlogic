# nonneural-qa

Open question answering with no neural network at inference: a Watson DeepQA-style pipeline over the
local English Wikipedia text and local documentation (man pages, Python standard-library docs).
Every answer quotes a cited passage or shows a computation over cited facts; otherwise it refuses.

Read `MAP-qa.md` first: it is the map of the whole design, the status of each piece and the log.

## Use

```python
from nnqa.api import answer
r = answer("Who wrote the novel Frankenstein?")
# {"answer": "Mary Shelley — Source: \"...\" (Wikipedia: ... (passage N))", "refused": False,
#  "confidence": 0.8, "citations": ["Wikipedia: ... (passage N)"], "route": "factoid", ...}
```

Command line (JSONL in, JSONL out): `python3 -m nnqa.api < questions.jsonl`, where each line is
`{"id": ..., "question": ...}`.

Workspace: `nnqa/workspace_adapter.py` is a worker for the PenLogic workspace's worker protocol;
its docstring shows the three-line `ws/worker_qa.py` the workspace owner can add.

## Data and index

| What | Where | Size |
|---|---|---|
| Wikipedia passage index (BM25, 41.1 M passages, 6.41 M articles, 9.1 M terms) | /srv/ai/projects/nonneural-qa-index | 4.8 GB |
| Type gazetteer from article leads (types.bin) and first names | same folder | 60 MB |
| Docs index (4,532 man pages, 197 Python modules) | /srv/ai/projects/nonneural-qa-index/docs (+ docs-src/docs.txt) | 90 MB |
| Supplement v1: articles missing from the HF 20231101 dump, from Wikimedia's CirrusSearch dump (18,745 articles) | /srv/ai/projects/nonneural-qa-index2/idx (+ snap/cirrus0_snap.txt) | 161 MB + 567 MB |
| Server binaries per protocol (p2 for tags up to qa-freeze-5, p3 from qa-freeze-6) | /srv/ai/projects/nonneural-qa-index/bin/ | 1.7 MB |
| Structure layer exports (structure-freeze-2, -3) | /media/trevor/ac1a2184-6372-4fc3-914c-df1aa95655bd/trevor/nonneural-qa/ | 94 MB each |

The index points into the original text shards (nonneural-lm/data/enwiki/shard0-2,
/srv/ai/projects/nonneural-lm-data/enwiki/more0-7); it does not copy the text. Rebuild:

```sh
cd idx && cargo build --release --offline
qaidx build OUT TMP SHARD...   # tokenise, 2 threads, SPIMI segments in TMP
qaidx merge OUT TMP            # postings.bin, dict.bin, dictoff.bin, passages.bin, articles.bin, titlekey.bin
qaidx types OUT                # types.bin, first_names.txt
python3 idx/make_docs.py docs.txt && qaidx build/merge for the docs index
```

## Evaluate

- `python3 eval/run_dev.py dev/dev.jsonl runs/x.jsonl [types]` — dev questions, graded with the same
  rules as the blind scorer.
- `python3 eval/train.py collect ...` / `fit ...` — candidate ranker and confidence (dev + synthetic only).
- `python3 eval/bench.py TASK SPLIT [LIMIT]` — ARC-Easy, ARC-Challenge, PIQA, WinoGrande, HellaSwag.
- Blind set (written by a separate agent; never read here):
  `python3 ../nonneural-qa-blind/score_blind.py --cmd "python3 -m nnqa.api"`.
