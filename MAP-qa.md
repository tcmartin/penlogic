# MAP-qa: open question answering without a neural network

This is the map of the whole question-answering system. It is kept current as pieces are built; each
section says what exists (built), what is planned, and what we learned. Read it before changing a piece.

## Goal and hard rule

Take an arbitrary question, answer it as well as possible, never make things up.
Every answer is grounded in either
1. a retrieved source passage that supports it, cited in the answer, or
2. a verified computation over cited facts.
Otherwise the system refuses. Precision (right ÷ answered) matters more than coverage.

## Where the design comes from

**IBM Watson DeepQA** (Ferrucci et al., "Building Watson: An Overview of the DeepQA Project", AI Magazine
31(3), 2010, doi:10.1609/aimag.v31i3.2303; read from the PDF copy at fi.muni.cz/~sojka/PV030/watson.pdf).
Facts checked in the paper:
- Pipeline: question analysis (focus, lexical answer type "LAT", question class, decomposition) →
  primary search → candidate generation → soft filtering → hypothesis and evidence scoring → final
  merging and ranking with trained models.
- LATs have a very long tail: in 20,000 Jeopardy clues about 12% had no explicit LAT, and the 200 most
  frequent LATs covered under 50% of clues. So a fixed type system can't be the backbone; type checking is
  one scorer among many.
- Primary search was tuned for recall: about 85% "binary recall" in the top 250 candidates. Several
  search engines (Indri and Lucene), document and passage search. For title-oriented sources (Wikipedia)
  the document title is itself a candidate; passages need entity extraction.
- Several hundred candidates per question; about 100 pass a cheap soft filter (e.g. LAT match).
- Supporting evidence retrieval: re-search with the candidate added as a required term. Passage scorers:
  term overlap, Smith-Waterman-style alignment of question and passage, logical-form alignment.
- Evidence dimensions: taxonomic (type), geospatial, temporal, source reliability, passage support,
  popularity, gender, name consistency, relational.
- Final ranking: answer merging (equivalent answers pooled), then a metalearner with per-question-class
  models produces calibrated confidence. Confidence decides whether to answer.
- Baselines on Jeopardy: PIQUANT and OpenEphyra below 15% accuracy; Watson reached about 85% precision at
  70% answered by the time of the paper (human winners: 85–95% precision at 40–50% answered).

**DrQA** (Chen, Fisch, Weston, Bordes, "Reading Wikipedia to Answer Open-Domain Questions", ACL 2017,
arXiv:1704.00051): retrieve Wikipedia articles with TF-IDF over hashed bigrams, then read them. We keep
the retrieve-then-read shape but the reader is code: typed extraction plus evidence scoring.

## Architecture (the whole loop)

```
question
  │
  ▼
[1 Question analysis]  class (factoid / definition / explanation / howto / yesno / compute / choice),
  │                    answer type, focus, key terms, constraints (years, numbers), subject entity
  ▼
[2 Primary search]     Rust BM25 passage index over all local Wikipedia + man pages
  │                    + exact-title lookup for the subject entity (Wikipedia title = entity)
  ▼
[3 Candidates]         typed spans from passages (names, places, dates, numbers), article titles,
  │                    "X is a Y" lead sentences, sentences for definition/explanation answers
  ▼
[4 Evidence scorers]   term/phrase overlap, alignment window, type match, neighbour-table soft match,
  │                    agreement across passages, source reliability (lead paragraph, subject article)
  ▼
[5 Merge + rank]       merge equivalent candidates, logistic model trained on dev, calibrated confidence
  │
  ▼
[6 Answer or refuse]   threshold chosen on dev for target precision; every answer carries citations
                       (article title + passage id + the supporting sentence)
```

Special routes share the same retrieval and citation machinery:
- definition: subject article's lead sentences;
- explanation / how-to: best supporting sentences, compressed and cited;
- yes/no: rewritten to a slot question or checked as a statement against passages;
- compute: decompose into fact lookups (birth year, founding year, height …), compute, cite each fact;
- multiple choice: score each option's evidence, answer only with a clear margin.

## Relation to the workspace's offline reader (astra, penlogic branch `workspace`)

Another agent already committed a grounded reader into the workspace (reader.py, reference.py,
library_index.py, title_index.c; indexes library.sqlite, primary.idx, extra.idx, science.sqlite). Its
search index is SQLite FTS5 over titles plus the **first 500 bytes** of each article, and a SciQ-trained
sentence ranker picks the sentence to show. It already handles "Who was X?", birth dates, "who was born
first" and some "why" questions, and it declines made-up subjects.

We keep a separate index because the two structures answer different needs:
- DeepQA-style candidate generation needs passages from the **whole article body** (and from other
  articles that mention the subject): "capital of Australia" is answered by a sentence in the Australia
  article's lead, "the longest bone" by a body sentence in another article. A 500-byte index can't find them.
- Passage-level BM25 with a required-term option ("search again with the candidate added", as Watson
  did for supporting evidence) needs postings per passage, not per article.
- Cost: 4.8 GB on /srv (41 M passages, 6.4 M articles, 9.1 M terms), built in ~2.5 h on the shared CPU.
What we add on top of it, which the reader lacks: question analysis (class, answer type, LAT), typed
candidates from many passages, evidence scorers that check the sentence answers the asked relation
(type match, window/adjacency alignment, subject-article support, agreement), a learned merge and a
calibrated confidence with a refusal threshold, computation over cited facts, and the multiple-choice
benchmarks. Both systems are scored on the same blind set (eval/astra_wrapper.py runs theirs read-only).

## Pieces and status

| Piece | File | Status |
|---|---|---|
| Passage index + server | `idx/` (Rust) | built: /srv/ai/projects/nonneural-qa-index (wiki 4.8 GB) + docs/ (man pages, Python stdlib; 84 k passages) |
| Question analysis | `nnqa/analyze.py` | planned |
| Retrieval client | `nnqa/search.py` | planned |
| Candidate generation | `nnqa/candidates.py` | planned |
| Evidence scorers | `nnqa/scorers.py` | planned |
| Ranker / confidence | `nnqa/rank.py` | planned |
| Answer routes | `nnqa/routes.py` | planned |
| API | `nnqa/api.py` → `answer(question)` | planned |
| Workspace adapter | `nnqa/workspace_adapter.py` | written (worker protocol) |
| Benchmarks | `eval/` | planned |

## Data

- Wikipedia text: 11 shards (19 GB): nonneural-lm/data/enwiki/shard0-2, /srv/ai/projects/nonneural-lm-data/enwiki/more0-7.
  Known gaps (reported by the blind-set writer): many major articles are missing, and numbers that came
  from unit-conversion templates are stripped ("with an area of , it is").
- Index location: `/srv/ai/projects/nonneural-qa-index/` (see README).

## Evaluation protocol

- Dev: my own dev questions in `dev/`, plus the train/validation splits of ARC, PIQA, WinoGrande, HellaSwag.
- Held-out: the test (or labelled) split of each benchmark, scored once per frozen tag.
- Blind set: 311 questions written by a separate agent in `../nonneural-qa-blind/` (never read by me);
  scored once per freeze with its own scorer, which prints only aggregates.

## Log

- 2027-01-01 04:20 — map written; Rust indexer written; blind set ready (311 questions).
- 2027-01-01 05:10 — full index built and checked; docs index built (ANSI codes stripped). Finding:
  some major articles are absent from the local dump (e.g. "Photosynthesis"), so definitions must fall
  back to other articles or refuse. First ranker fit on the partial index: candidate recall 90% but top-1
  only ~50% — spans like "Montreal and Toronto" and titles glued to names ("Senator Barack Obama");
  fixed by splitting coordinated spans and adding suffix candidates. Server startup under the CPU load
  took 5 min (building the term table); now the term table is memory-mapped and startup is instant.
