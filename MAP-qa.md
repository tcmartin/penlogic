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
| Passage index + server | `idx/src/main.rs` (Rust, `qaidx`) | built: BM25 over 41.1 M passages (wiki, 4.8 GB) + docs index (man pages, Python stdlib). Commands: S search (weights, required terms, passage range), T title, A article, L batch leads, Y batch types, D doc freq, C co-occurrence counts |
| Type gazetteer | `qaidx types` → types.bin, first_names.txt | built: every article's lead classified person/place/org/work/other/disambiguation (1.85 M people, 1.07 M places) |
| Question analysis | `nnqa/analyze.py` | class, answer type, LAT, entities, subject, options |
| Retrieval client | `nnqa/search.py` | done |
| Candidates + features | `nnqa/factoid.py` | typed spans (coordination split, title/demonym stripping), ~30 evidence features, supporting-evidence re-search for the top 10 |
| Ranker / confidence | `nnqa/rank.py`, `eval/train.py` | pairwise logistic ranker (first pass without and final pass with evidence features), logistic confidence over the top candidate, threshold chosen on a held-back tune split of dev |
| Definition route | `nnqa/api.py: definition` | own article's lead if it exists and is the right kind of thing; else definitional sentences ("A volcano is a ...") anywhere, with fiction/instance filters |
| Explanation route | `nnqa/api.py: explanation` | topic noun required in the sentence, cue words, fiction and list penalties; best sentence + neighbour; hand confidence, strict threshold |
| How-to route | `nnqa/api.py: howto` | finds the command's man page, picks the option line; else Wikipedia explanation |
| Yes/no route | `nnqa/api.py: yesno` | slot rewrite ("Is X the capital of Y" → "What is the capital of Y"), class membership via definitions, strict in-order statement support; "no" only via a confident contradicting slot answer |
| Compute route | `nnqa/api.py: compute` | safe arithmetic; life dates from leads; event years from the entity's own article; differences and orderings; every fact cited |
| Multiple choice | `nnqa/api.py: choice_feats/choice` | per-option evidence search, learned logistic over option features (ARC train) |
| PMI scorer | `eval/pmi_bench.py` | word co-occurrence for PIQA/HellaSwag/WinoGrande (chance-level on PIQA dev: 47%) |
| API | `nnqa/api.py: answer()` | JSON lines CLI: `python3 -m nnqa.api` |
| Workspace adapter | `nnqa/workspace_adapter.py` | worker protocol, see docstring |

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
- 05:20 — **the local dump is missing many central articles** (Autism, Photosynthesis, Jane Austen,
  Isaac Newton, Moon, Water, Paris, Volcano, DNA, Vaccine, Earthquake …; 31 of 52 core science/humanities
  titles checked). Their neighbours in dump order are present, so the gap is upstream of the index.
  Consequence: definitions and facts must come from other articles that mention the subject; the
  gazetteer, definition patterns and evidence re-search were built for that.
- 05:35 — ranker v3 (pairwise, evidence re-search, gazetteer types, demonym filter) on dev factoids:
  top-1 0.59 train / 0.65 tune; precision 0.86 at confidence ≥ 0.7 on tune. Candidate recall 0.90.
- 05:45 — yes/no on dev: 5 right of 6 answered (70% refused). The Toronto error ("capital of Ontario and
  the largest city in Canada") led to a rule: no other named thing inside the matched span.
- The byte LM (nonneural-lm bytes2) could score PIQA/HellaSwag continuations, but under current memory
  pressure its suffix-array lookups page-fault: 18 CPU-seconds in 19 minutes, no warm-up finished. Dropped.
- 06:35 — **qa-freeze-1** (ad768d0). Blind set (311 questions written by a separate agent), scored once:
  74 correct of 89 answered (precision 0.831), accuracy 0.238, refusal rate 0.714; all 32 unanswerable
  questions refused; every answer cited. By type: factoid 28/30 (0.93), definition 32/37 (0.86),
  how-to 5/8, compute 5/8, yes/no 2/4, multiple choice 2/2, explanation 0 answered (all refused).
  The workspace's offline reader on the same set: 79 correct of 135 answered (0.585), accuracy 0.254,
  3 unanswerable questions answered; strongest on definitions (30/39) and weakest on how-to and yes/no.
  So the DeepQA-style pipeline trades ~5 correct answers for ~41 fewer wrong ones.
- 07:00 — manual review of the blind run by the blind-set author (counts and patterns only). The scorer
  had credited 3 answers because the article title inside the answer's citation tag matched the gold
  answer; it now strips citation tags before grading. Rescored qa-freeze-1: **69 of 89 answered correct
  (precision 0.775)**; by hand 0.78–0.81. Astra's reader unchanged at 79/135 (0.585; by hand 0.53–0.59).
  About 17 confident wrong answers in qa-freeze-1: wrong phrase taken from a relevant sentence (~7),
  an option from the wrong command's man page (5), yes/no by word overlap (2), wrong entry of a
  disambiguation page (1), a lifespan comparison naming the wrong person (1), off-target definitions (2).
  190 refusals were answerable from the local text (all 38 explanations, 82 factoids).
- 07:40 — dev run at qa-freeze-1 (258 dev questions; the ranker saw ~65% of the dev factoids in
  training, so this is optimistic): 81 of 91 answered correct (0.89), refusal 0.65.
- Held-out benchmarks at qa-freeze-1 (see results/qa-freeze-1/): ARC-Easy test 60.8% on a random
  500 (always answering; 14/15 at its own confidence threshold); PIQA validation 53.3% (chance 50);
  WinoGrande validation 49.6% (chance 50). Word co-occurrence carries no signal for PIQA/WinoGrande;
  these need a language model's sense of plausibility, which the byte LM could supply if its tables
  fit in memory.
- Branch `dev2` (worktree ../nonneural-qa-dev, not frozen): possessive and demonym filters, a
  specific answer type (river, ocean, city) must be confirmed by the candidate's own lead, numeric
  answer types for "boiling point" etc., how-to only from a named command's man page, lifespan
  comparisons. Dev-driven; the last two also address failure patterns the blind review reported, so
  a blind score of dev2 would no longer be fully blind.
- 08:55 — ARC-Challenge test 27.0% on a random 500 (chance 25%); HellaSwag validation (random 1000)
  with word co-occurrence 25.0% (chance 25%).
- 09:00 — **qa-freeze-2** (branch dev2, 5155c7e; changes listed at 07:40), blind set scored once with
  the fixed scorer: **81 correct of 98 answered (precision 0.827), accuracy 0.260**, all 32
  unanswerable refused; factoid 38/42, definition 32/37, how-to 3/4, compute 4/8, yes/no 2/5, choice 2/2,
  explanation 0 answered. Dev: 90/100 (was 81/91). Caveat: two of the changes (how-to needs a named
  command; lifespan comparisons) answer failure patterns the blind review named, so this score is not
  fully blind. Compared with astra's reader (79 correct / 135 answered, 0.585), freeze-2 gets more
  right answers and about a third as many wrong ones.

## What would help most (data)

1. A complete English Wikipedia dump (e.g. Hugging Face `wikimedia/wikipedia`, config `20231101.en`,
   about 20 GB of parquet, 6.4 M articles). The local shards lack many central articles, and those
   are exactly what definitions, explanations and "who/what is" facts need.
2. Wikidata (a truthy-statements dump, ~30–50 GB compressed; or a filtered subset of a few GB) for
   exact relations (capital of, author of, date of birth) and a proper type system.
3. Real question–answer pairs for training the ranker and calibrator: TriviaQA (rc.wikipedia, ~2.5 GB),
   Natural Questions open (~1 GB short answers), WebQuestions/ComplexWebQuestions (small).
4. For the commonsense benchmarks, no retrieval method helps; the byte LM needs its tables in RAM
   (or a smaller pruned table) to score continuations.

## Round 3 (structure layer, fresh blind set)

- 09:30 — **Adapter bug**: qa-freeze-2 accidentally committed `idx/target2` as a symlink to the live build;
  merging it deleted the real build, so the Python fell back to the oldest server binary, which lacks the
  batch commands: every workspace call failed ("KeyError: 'leads'"). Fix: the server has a protocol version
  (`PROTO`, now 2, printed in its ready line and by `qaidx version`); a frozen copy per protocol is kept with
  the index (`/srv/ai/projects/nonneural-qa-index/bin/qaidx-p2`); the client uses only a server that reports
  its own protocol and otherwise fails with a clear error; the adapter's ready line says `"ready": false`
  with the reason. Tag **qa-freeze-2.1** = qa-freeze-2 + this fix, tested from a `git archive` export.
- Frame features (nonneural-structure, structure-freeze-1): the question's frame with the wh role; for the
  top 15 candidates, frames of their best support sentences: predicate similarity (same lemma, same
  VerbNet class, neighbour-table similarity), whether the candidate fills the asked role (`fr_slot`),
  agreement of the other roles (`fr_agree`), their product (`fr_all`), and `fr_wrong` when the candidate
  fills a role the question already names ("Modern Prometheus" as the theme of "write" when the
  question asks for the agent). "When did X V?" questions, which the parser leaves without a frame, are
  rewritten as "X did V." first.
  Preliminary fit (dev frames + old synthetic): tune top-1 0.69 (was 0.63), precision 0.905 at
  confidence 0.7 on tune. Learned weights: fr_all +1.5, fr_agree +1.4, fr_wrong −0.5.
- Frame-based explanations: reason / means / purpose clauses (because, since, so that, by -ing, through,
  due to, to + verb) attached to a predicate that matches the question's event with the same role heads;
  "What causes X" via "X is caused by / results from / occurs when"; copular "Why is X Y" via a reason
  clause with X as grammatical subject and Y before it. Filters: no hedges or negation, no concessive
  openers, the topic not narrowed by a compound, relative clause or modifier ("Brane inflation",
  "Birds that nest ..."). On 44 dev explanation questions: 4 answered, 2 by the strict key-point grader,
  about 3.5 by my reading (the sky, acid rain, ice floating; migration partly). Before the filters it
  answered 6–9 with 1–3 right, so the filters trade coverage for precision.
- 10:00 — **qa-freeze-3** (bfab483). Dev (258; optimistic, ranker saw part of it): 88/98 (0.90), factoid
  57/61, explanation 1/2. Fresh blind set 2 (310 questions, no overlap with set 1), scored once:
  **97 correct of 117 answered (precision 0.829), accuracy 0.313, refusal 0.623; 31 of 32 unanswerable
  refused**. By type: factoid 39/45, definition 37/39, explanation 1/5, how-to 2/6, yes/no 5/5, compute
  10/13, multiple choice 3/3. Astra's reader on set 2: 89/146 (0.610), accuracy 0.287, 3 unanswerable
  answered.
- 11:10 — Baseline on set 2 for an honest comparison: **qa-freeze-2.1 (no frames) scored 94/105
  (precision 0.895), accuracy 0.303**, 30 of 32 unanswerable refused. So round 3 bought +3 correct answers
  for +9 wrong ones. Where the extra errors came from (set-2 aggregates plus the blind author's review):
  factoid 37/41 → 39/45 (frames add answers, about half wrong: country/continent where a person or river
  was asked); explanation 0/0 → 1/5 (the frame route's dev precision did not carry over; 2 of 5 right by
  hand); how-to 2/4 → 2/6 and compute 10/11 → 10/13, both through fallbacks (how-to falls back to the
  Wikipedia explanation route, which now answers; a refused compute question falls back to the factoid
  ranker and returns a date fragment). Manual precision of freeze-3: about 0.83.
  Lessons for the next round (not applied, since they come from set-2 results): no fallback from how-to
  to Wikipedia or from compute to factoid; keep explanation answers off until a larger dev set shows
  precision; the answer-type check must use the specific type word ("river", "state", "person") against
  the candidate's own lead, as a filter rather than a weak feature.

## Round 4

- Applied the round-3 lessons: no how-to → Wikipedia fallback, no compute → factoid fallback, explanation
  routes off by default (thresholds 1.01; the code stays), and a hard answer-type filter against each
  candidate's own opening paragraph: a person question drops candidates the type list calls a place,
  organisation or work; a place/organisation/work question drops people; a specific place word ("river",
  "state", "mountain", "capital") or an organisation/work word must appear in the candidate's own lead.
  Candidates without an article are left to the ranker.
- Re-collected features with frames for 140 dev factoids, 109 set-2 factoids and 579 synthetic questions
  (two processes, ~2 h). The ranker and calibrator were fitted without set 2; set 2's factoids were used
  only to pick the threshold (0.8) and to compare with qa-freeze-2.1. Set-2 held-out factoids: top-1
  0.67; at confidence 0.8, 44 answered, 41 right (0.93). Learned frame weights are now steadier:
  fr_wrong −1.5, fr_slot +1.0, fr_all +0.6, fr_agree +0.6.
- Whole set 2 through the official scorer (set 2 is dev now): **101/109 (0.927), coverage 0.352**, against
  qa-freeze-2.1's 94/105 (0.895, 0.339) on the same set. It beats 2.1 on precision at higher coverage, so
  it was frozen as **qa-freeze-4** (51c3267) and scored once on the fresh blind set 3, with qa-freeze-2.1 on
  set 3 for comparison.
- 12:25 — **Blind set 3** (308 questions, fresh), scored once each:
  qa-freeze-4 **77/89 (precision 0.865), accuracy 0.250, all 32 unanswerable refused** (factoid 36/38,
  definition 33/39, how-to 1/4, yes/no 2/3, compute 1/1, multiple choice 4/4, explanation off);
  qa-freeze-2.1 74/94 (0.787), accuracy 0.240, 31/32 (factoid 33/41); astra's reader 79/127 (0.622),
  accuracy 0.256, 29/32. On set 3 freeze-4 answers 5 fewer questions than 2.1 but gets 3 more right and
  8 fewer wrong; the factoid gain is the type filter plus frames (0.95 vs 0.80). Compute coverage on
  set 3 is very low (1 of 24 answered): without the factoid fallback, only questions the compute parser
  understands are answered.
- Manual review of set 3 by the blind author: qa-freeze-4 about **81/89 (0.91) by hand** (the scorer misses
  4 correct one-line definitions), 8 confident false answers (2.1: about 78/94 = 0.83, ~17 false). Fixed by
  the type filter: "place or ocean instead of a person" (6 → 2). Still open: yes/no polarity (an aborted
  mission read as done), how-to option choice, pathogen-vs-carrier type slips, and compute coverage:
  ages phrased "when executed / when she disappeared" and two-article comparisons ("years between",
  "which came first") are not parsed, so 23 of 24 compute questions were refused.
- Next: widen the compute parser (age at any dated event in the lead, two-article comparisons) with its
  own verified-fact checks; yes/no must read negation and modality ("intended", "aborted", "planned")
  in the support sentence; how-to option ranking by the verb's frame; a larger explanation dev set before
  turning explanations back on.

## Round 5 (coverage without losing precision)

- **Spot-check failures from the workspace.**
  - "What is the capital of France?" was refused because of the type filter: the title key for "Paris"
    matched ".paris" (the internet domain; the Paris article itself is missing), whose lead doesn't say
    "capital". Leads are now accepted only when the article title equals the candidate. France → Paris
    (cited from the France article).
  - "In which year did the Berlin Wall fall?" had the right answer at confidence 0.57. New route for
    "In which year did X V?": a date in the same sentence as the verb V in X's own article, where the
    verb's grammatical subject is X (structure layer); else the start or end of the period X's lead gives
    ("fall", "end" → end). Berlin Wall → 1989, Titanic → 1912, American Civil War ended → 1865.
  - "Who wrote Pride and Prejudice?": both Pride and Prejudice and Jane Austen are missing from the dump.
  - "What's the sum of Delphine's rounds, minus her best round?": arithmetic words with no numbers in the
    question → refuse ("values not given").
- **Common-questions list** (dev/common.jsonl, 116 very common questions I wrote): 41 answered, 41 right
  (one wrong). Of the 75 failures, **57 involve a missing subject or answer article** in the local dump;
  18 have both articles present (ranking or type errors). 23 of the 41 right answers were found despite
  a missing article. Overall, 60 of the 116 subject articles and 45 of the answer articles are absent.
- **Compute** (nnqa/compute2.py): ages at death or at any event dated in the lead ("disappeared",
  "executed", "flew solo ... in 1927"), durations ("how many years did X reign/last/rule"), differences
  and orderings across two articles, "the Tang" + question noun → "Tang dynasty", surnames resolved only
  when one person article dominates, lifespan comparisons, ties reported. The local text lost the dash in
  many date ranges ("4 June 173829 January 1820"); ranges are repaired before parsing. All dev compute
  questions (66): 33 right, 0 wrong, 33 refused (was about 10 answered).
- **Yes/no** (72 dev questions from dev + sets 2–3): modal or negated support sentences ("was intended to
  land on the Moon, but ... aborted") → "No" or refuse; nationality clash in the subject's lead
  ("Greek philosopher" vs "Roman") → "No"; location: yes only if the asked country/continent is the only
  one the lead names, "No" if exactly one other is named; "caused/spread by" with a pathogen clash;
  adjectives in the lead ("landlocked"). 25 of 26 answered right (was 16 of 17).
- **How-to**: command discovery from man-page NAME lines when no command is named; "qualifiers" (what the
  question asks beyond the command's purpose, e.g. "numerically", "with a message") must match an option,
  else the answer is the command's description and usage. Dev (52): 5 of 8 by the grader; still weak.
- **Factoid thresholds per answer type** fitted on sets 2–3: PERSON 0.75, PLACE 0.75, THING 0.8, DATE 0.55,
  NUMBER 0.9, ORG/WORK 0.8.
- Structure layer pinned: an export of structure-freeze-2 on the Toshiba drive (94 MB), so the live
  structure repo's work in progress doesn't change answers.
- Set 3 (now dev; compute, yes/no and how-to were developed partly on it), official scorer: **99/108
  (0.917), coverage 0.351** vs freeze-4's 77/89 (0.865, 0.289). Frozen as **qa-freeze-5** (d83207a).
- 14:05 — **Blind set 4** (310 fresh questions: mostly animals, plants, food, music and art, sport, plus
  lifespans and founding dates), scored once each: **qa-freeze-5 63/77 (0.818), accuracy 0.203**, 31/32
  unanswerable refused; **qa-freeze-4 61/78 (0.782), accuracy 0.197**, 31/32. By type (5 vs 4): compute
  13/13 vs 8/8, how-to 1/2 vs 2/5, factoid 11/14 vs 13/16, definition 30/38 vs 30/39, yes/no 4/5 both,
  multiple choice 4/4 both. So round 5 helps compute and how-to precision, but factoid coverage on this
  set is very low for both freezes (about 14 of 108 answered): its answers are mostly "things" (animals,
  plants, foods, instruments), where candidate generation and typing are weakest.
- Manual review of set 4 (blind author): qa-freeze-5 about **70/77 (0.91) by hand**, 7 confident false
  answers (4 same-name collisions via disambiguation/list pages, 1 yes/no polarity, 1 wrong man page,
  1 fictional world); qa-freeze-4 about 67/78 (0.86). **Why factoid coverage is low:** of 94 refused
  factoids, 58 are *reverse lookups* ("which animal has ...", "what is the name of the dish made of ...")
  whose answer is the title of an article whose first paragraph matches the description (32 animals,
  13 plants/foods/drinks, 5 instruments, 4 events, 4 styles/genres/forms); the other 36 are forward
  questions whose answer is in the subject's own lead (25 in the first paragraph).
- **Next (round 6):** a title-oriented candidate generator, as DeepQA did for title-oriented sources: BM25
  over lead passages only, candidate = article title, scored by description coverage and type (the lead's
  "is a species of / dish / instrument"); plus subject-lead extraction for forward questions; and a
  collision guard (never answer from disambiguation, list or same-name band/show pages unless the
  question names them). Expected to reach most of the 58 + 25.

## Round 6 (full Wikipedia, public benchmarks)

- **The Hugging Face dump is the source of the gaps.** wikimedia/wikipedia 20231101.en (6,407,814 articles)
  is the same dump the old shards came from (only ~100 titles differ) and itself lacks Autism, DNA, Isaac
  Newton, Jane Austen, Moon, Paris, Photosynthesis, Volcano, Water… (English Wikipedia has ~6.8 M
  articles). It was deleted.
- **Supplement from Wikimedia's CirrusSearch content dump** (enwiki-20251222, 43 GB gz, plain text),
  streamed through gunzip and a title filter (idx/cirrus_missing.py); only articles absent from the old
  index are kept, written as ' = Title = ' shards with ~90-word paragraphs (Cirrus text has no paragraph
  breaks; its opening_text becomes the first paragraph). The stream runs at ~120 MB/min of compressed
  input (~6 h). Supplement index v1 = the first 594 MB of kept articles (18,745 articles, page-id order, so
  the oldest and most central pages: Paris, Jane Austen, Photosynthesis, Isaac Newton, Moon ...);
  index 161 MB at /srv/ai/projects/nonneural-qa-index2/idx. The client (nnqa/search.py `Multi`) queries the
  main and supplement servers as one index (supplement ids offset by 10^9 passages / 10^8 articles).
- **Server protocol 3:** lead-only search ("SL"); binaries kept per protocol in the index's bin/ folder.
- **Title-from-lead candidates** (DeepQA's title-oriented source): 12 lead-only hits per question join the
  passage pool; their titles become candidates; features lead_title, lead_cov (question coverage in that
  lead), same_name_page (disambiguation, band, album, film, TV series, surname pages).
- **Truecasing** for lower-case questions (NQ style): multi-word Wikipedia titles, and single words that
  are names of people, places, organisations or works and not lower-case dictionary words.
- **Structure layer:** structure-freeze-3 gives question frames for 353 of 358 dev factoids (freeze-2:
  239), 321 with an explicit wh role (212). Its answer types are coarser than mine ("capital", "river" →
  THING), so my analyzer keeps the answer type and freeze-3 supplies frames. Pinned as an export on the
  Toshiba drive.
- **Training data:** 900 TriviaQA-train + 900 NQ-open-train questions (plus dev, set 2, set 3) collected
  with all features; TriviaQA validation and NQ-open validation (the standard NQ-open test set) untouched.
- Speed: token and content analysis cached (9.3 s → 2.7 s for a cold factoid question), evidence
  re-search for the top 6 candidates instead of 10.
- Training (eval/train.py, TUNE_PREFIX=b2,b3): 326 TriviaQA-train + 491 NQ-open-train + 140 dev questions
  for the ranker and calibrator (the TriviaQA/NQ collection was stopped at ~800 of 1,800 for time: each
  question costs ~10 s on the loaded machine); sets 2 and 3 held out for thresholds. Tune (218 factoids of
  sets 2–3): top-1 0.68; at confidence 0.6, 103 answered, 97 right (0.94). Train (TQA/NQ): candidate recall
  0.57, top-1 0.27 — open-domain trivia is much harder than our sets.
- Thresholds: per type from sets 2–3, with a floor of 0.6 for person/place/thing chosen on the common list.
  Relational answer-type words ("capital", "symbol", "author") may not appear inside the answer
  ("Australian Capital Territory", "chemical element").
- Common list (116) with supplement v1: 56 answered, 51 right before the floor; at the chosen thresholds
  47 answered, 45 right (round 5: 42 answered, 41 right). 34 of the right answers are questions whose
  article was missing from the old index.
- **qa-freeze-6** (dd72ed1): main index + supplement v1 (/srv/ai/projects/nonneural-qa-index2/idx, keep it
  unchanged: the tag depends on it), protocol 3 binary (bin/qaidx-p3), structure-freeze-3 export.
- 17:10 — **Blind set 5** (305 fresh questions; 144 of 273 answerable ones rely only on supplement
  articles), scored once each: **qa-freeze-6 103/113 (0.912), accuracy 0.338, 32/32 unanswerable refused;
  about 105/113 (0.93) by hand**. qa-freeze-5 58/74 (0.784), accuracy 0.190 (about 0.85 by hand). By type
  (6 vs 5): factoid 36/42 vs 25/32, definition 40/42 vs 23/31, compute 14/14 vs 2/2, yes/no 8/10 vs 5/5,
  how-to 2/2 vs 2/2, multiple choice 2/2 vs 1/1. Supplement-only questions: freeze-6 answered 69 of 144
  (0.93 precision); old-shard questions: 42 of 114 (0.93). freeze-5 on supplement questions: 30 answered,
  21 right.
- Confident false answers of freeze-6 (8): right sentence but wrong phrase (3), a related entity (other
  spouse, later prime minister, neighbouring range) (3), yes/no ("sometimes inaccurately called X" read as
  "is X"; a "no" from an irrelevant passage) (2). Refused factoids (62): 46 reverse lookups where the
  question paraphrases the first paragraph (superlatives, "first X to", "bordered by / between A and B"),
  16 forward questions (14 answered in the subject's first paragraph).
- Cirrus stream: after 2 h 50 min, 1.39 M of ~7 M documents read, 120 k articles kept (8.6% of pages are
  missing from the HF dump; the share falls with page id). At this rate it finishes in ~11 h; supplement v2
  (all of it) is left for the next round. qa-freeze-6 stays pinned to v1.
- Public numbers at qa-freeze-6 (held out until the tag; random 500-question samples because each question
  costs ~10 s here):
  - **TriviaQA** (rc.nocontext validation, 500 random of 9,960 unique questions; not the 11,313 "unfiltered"
    dev set, which we don't have): answered 62, exact match 45 → **EM precision 0.726, EM accuracy 0.090**
    (refusal = wrong).
  - **NQ-open test** (the 3,610-question validation split used as test in open-domain QA; 500 random):
    answered 35, exact match 5 → **EM precision 0.143, EM accuracy 0.010**. NQ's questions (lower case,
    pop culture, "who played X in Y") are far from our calibration data: most answered ones are wrong
    (an actor's character instead of the actor, a related singer). The confidence model is miscalibrated
    there; the thresholds were chosen on our own sets.
  - Published, for scale (Karpukhin et al. 2020, DPR, Table 4, test EM, neural readers): BM25 + BERT reader
    NQ 32.6 / TriviaQA 52.4; ORQA 33.3 / 45.0; DPR 41.5 / 56.8. BM25 top-20 retrieval contains the answer
    for 59.1% (NQ) / 66.9% (TriviaQA) of questions.
- Common list (116) at qa-freeze-6: **50 answered, 49 right (0.98)**, refusal 0.57 (round 5: 42 / 41).
- 20:40 — Push rule (Trevor): commit at each freeze and run nonneural-lm/jobs/push/push_all.sh. TriviaQA/NQ
  question copies (dev/tqa_train.jsonl, dev/nq_train.jsonl) were removed from the whole history with
  git filter-branch before the first push; they now live untracked in runs/data/. Tag hashes before round 6
  are unchanged; **qa-freeze-6 is now 414447b** (was dd72ed1; same code and model, minus those two files).

## Round 7 (calibration at scale, reverse lookups, full supplement)

- **Supplement v2:** the Cirrus stream finished: 7,109,861 content pages read, **911,574 kept** (pages absent
  from the HF dump; 12.8% of English Wikipedia), 4.9 GB of text in 3 shards. Index v2 (911,570 articles, 7.27 M
  passages, 6.2 M terms) = 1.3 GB at /srv/ai/projects/nonneural-qa-index2/idx_v2; v1 stays unchanged for
  qa-freeze-6. Together with the main index: 7.32 M articles, 48.3 M passages.
- **Paraphrase similarity** (nnqa/para.py): exact lemma, the weight-derived neighbour table, and 2.83 M
  English ConceptNet 5 relations (Synonym/FormOf 0.9, SimilarTo 0.8, DerivedFrom 0.75, IsA 0.6, RelatedTo 0.5
  …; antonyms block). New candidate features: **pp_cov** (how much of the question an article's opening
  sentences restate, with paraphrase credit), **sup** (the question's superlatives/ordinals are present),
  **fr_conflict** (in a frame that matches the question, the asked role is filled by something else: the
  other spouse, the character rather than the actor). Lead-only retrieval widened to 25 hits.
- **Not built: a relation index over all opening sentences.** Parsing 7.3 M opening sentences with the
  structure layer would take ~20 CPU-hours here; frames are computed at query time on the retrieved leads
  instead.
- structure-freeze-4 exported; on 358 dev factoids it gives the same question-frame coverage as freeze-3
  (353 / 321 with wh role), so freeze-3 stays pinned.
- **Calibration at scale:** features for 1,001 TriviaQA-train + 1,266 NQ-train + 358 dev/set questions
  (~6 h, 2 processes; stopped there for time). Ranker and calibrator trained on 1,940; thresholds chosen on
  sets 2–3 plus held-out TriviaQA/NQ-train slices (201 + 266). The calibrator learned a strong penalty for
  lower-case (NQ-style) questions (q_lower −1.18). On the tune pools: sets 2–3 93/99 right (0.94), TQA slice
  17/23 (0.74), NQ slice 1/1.
- TriviaQA/NQ question copies were purged from the git history before the first push (runs/data/).
- **qa-freeze-7** (0c4562b): main index + supplement v2, protocol 3, structure-freeze-3.
- 21:35 — **Blind set 6** (296 fresh questions; 124 of 264 answerable rely only on supplement articles;
  about half the factoids are reverse lookups), scored once each:
  **qa-freeze-7 82/90 (0.911), accuracy 0.277** (83/90 = 0.92 by hand); **qa-freeze-6 86/94 (0.915), accuracy
  0.291** (87/94 = 0.93 by hand). Both refused all 32 unanswerable questions and make the same 7 mistakes.
  **freeze-7 does not beat freeze-6.** By hand: freeze-7 alone right on 4, freeze-6 alone right on 8.
  Reverse lookups: freeze-7 17/17 answered right, freeze-6 16/16 (of 53). Forward factoids: 13/16 vs 18/21
  (of 50). Supplement-only questions: freeze-7 31 of 36 answered (of 124), freeze-6 37 of 42.
  Diagnosis (blind author): 30 of freeze-7's refused forward factoids name a supplement subject whose own
  article states the answer in its first paragraph; the refit calibrator/thresholds (pooled with the much
  harder TriviaQA/NQ slices) are stricter on our kind of question, and the larger index may dilute retrieval.
  The 7 shared errors: wrong phrase from the right sentence (3), Cirrus page boilerplate taken as a
  definition ("Wikifunctions has a function…", "Unsolved problem in physics") (2), Tropic of Capricorn for
  Cancer (1), a definition missing its stripped formula (1).
  Recommendation: keep the workspace on qa-freeze-6 until a freeze beats it on a fresh set.
- The blind-set repo (nonneural-qa-blind) must never be pushed: it would expose the questions.
- **qa-freeze-7 public numbers** (2,000 random questions each, held out until the tag):
  TriviaQA (rc validation): answered 235, EM 171 → **precision 0.728, accuracy 0.086**; NQ-open test:
  answered 47, EM 25 → **precision 0.532, accuracy 0.013** (freeze-6 on 500: NQ 0.143 / 0.010, TriviaQA
  0.726 / 0.090). The lower-case feature made NQ answers rarer and far more precise.

## Round 8 (thresholds by question style, retrieval with v2)

- **Question-style model** (nnqa/style.py): logistic over surface features (lower case, no question mark,
  length, digits, quotes, "which"/wh opening, pop-culture words, capital ratio), our sets vs TriviaQA/NQ
  training questions, 0.88 held-out accuracy. Style probability is a calibrator feature, and thresholds are
  kept per style bucket: **ours** fitted only on sets 2, 3 and 5 (set 5 is dev now), **public** only on the
  TriviaQA/NQ calibration slices, so the public pool no longer tightens our cuts.
- **Retrieval recall with v2** (eval/recall.py, set 5 factoids and definitions, gold support article among
  retrieved passages): main+v1: supplement-only 0.49 (75), old-shard 0.86 (74); main+v2: supplement-only
  0.67, old-shard 0.81. So v2 adds the later supplement articles but dilutes old-shard retrieval a little,
  and supplement articles are retrieved far less often than old-shard ones. The misses are mostly reverse
  lookups whose answer is the supplement article (Tim Berners-Lee, Oxygen, George Washington…): the
  supplement's long opening paragraphs lose the merged BM25 top-k to shorter main-index passages. Fix:
  each index keeps its own best hits (all 25 lead hits from each; k/2 passage hits from the supplement).
  With the fix (main+v2): **supplement-only recall 0.85 (lead hits 0.75), old-shard 0.88 (lead hits 0.59)**.
- Dev checks before the freeze: set 5 (dev now; used for the "ours" thresholds) **106/114 (0.930)** vs freeze-6's
  blind 103/113; common list 55/58 (0.948; freeze-6 49/50). Errors left on the common list: "São Paulo" from a
  disambiguation page (now disambiguation pages support nothing), "Earth" for the largest planet (from
  Super-Earth), "Liberty Island" for where the Statue of Liberty is.
- **qa-freeze-8** (aab55ca). push_all.sh could not be run from this session: auto mode blocked pushing to the
  public repo; the coordinator's push service covers it.
- **Blind set 7** (302 fresh questions; 135 of 270 answerable rely on the supplement, 68 of them on cirrus1/2;
  56 of 105 factoids are reverse lookups), scored once each: **qa-freeze-8 99/107 (0.925), accuracy 0.328**,
  31/32 unanswerable refused; **qa-freeze-6 84/92 (0.913), accuracy 0.278**, 32/32. By type (8 vs 6): factoid
  42/44 vs 36/38, definition 35/37 vs 28/33, compute 16/16 vs 14/14, yes/no 2/4 vs 1/2, how-to 2/2 both,
  multiple choice 2/2 vs 3/3, explanation 0/1 vs 0/0. **freeze-8 beats freeze-6: +15 right answers at the same
  8 wrong.**
- Stopped here (Trevor: everything becomes one unified system in tcmartin/penlogic). freeze-8's 2,000-question
  public runs were not started. Indexes and supplement stay in place for the unified system.
