# API of the code-only in-context learner (version 1.6)

For the shared workspace and any other caller. Import from `icl.api` only; everything else is internal and may
change. Compatible changes bump the minor version (`icl.api.API_VERSION`); a breaking change would bump the
major version and be announced in this file first.

Python 3.9+, numpy. Word tasks also need `data/wordvec.npz` (rebuild: `python weights/extract_vectors.py`,
weights only) and the Glimmer head tables in `nonneural-lm/mechanisms-deep/tables` (read-only).

## `solve(examples, query, skill=None, depth=2, pool=True, ranker=False) -> Answer`

v1.6 (Jan 2, round 7), backward-compatible: the 40 s budget is a hard stop inside searches, fits and
leave-one-out (no task over 40 s on dev); list pool + 116 operations from a list grammar (element-wise with list
statistics, permutations by key, structure); sequences gain a predicate-filtered-naturals recogniser and more
generated library sequences. New `fit_representation(examples, learned=True)` returns an exportable fitted map for
same-shape grids: `RepMap.predict(grid)` and `RepMap.export()` -> {feature_ids, weights, xtx, xty, lambda, ops};
features are the fixed cell features plus the one-hot outputs of 40 operations selected across 662 RE-ARC/BARC
tasks (`data/learned_feats.json`).

v1.5 (Jan 2, round 6), backward-compatible: `solve(..., rep=True)` runs a representation fit (ridge on fixed
feature maps: grid cells, list elements, numbers, lists; `icl.repfit`) next to the program search; it answers alone
above its threshold and raises confidence when it agrees; `Answer.routes` reports what each route said. The ARC
agent's transforms (arc-freeze-4, 125 distinct from ours) join the grid pool. Thresholds per route and fitter
kind live in `data/thresholds_r6.json`. Every operation call runs under a 0.25 s CPU limit (SIGPROF), which does
not disturb a caller's own SIGALRM.

v1.4 (Jan 1, round 5), backward-compatible: confidence = leave-one-out accuracy times
sigmoid((bits in the example outputs - bits to name the program in the search space actually explored - margin)
/ scale), where a known step costs log2(number of operations of its input kind) and a fitted step log2(number of
fitters) plus its parameter bits; constants tuned on the round 2-3 blind sets (`data/conf_rule.json`); compose
answers need confidence 0.5. WordNet is used through a fitter that picks the relation and sense that explain
every example (`fit:wordnet`), instead of fixed first-sense lookups. Mined operations are deterministic only;
the search expands the cheapest states and operations first with a beam on every layer after the first.
`register_ops` and `set_cost_overrides(bits=...)` still apply (bits overrides replace the log2 pool size).

v1.3 (Jan 1, round 4), backward-compatible: `solve()` composes up to 3 steps by default (`depth=3`; deep
layers expand only the states closest to the targets); new operation pools mined from `re`/string methods,
int/binary formatting, `more_itertools` and `scipy.ndimage`; WordNet relations for words (hypernym, hyponym,
synonym, antonym, part/member, derivational forms; needs `data/nltk_data/corpora/wordnet.zip`, a link to
/srv/ai/datasets/nlp/nltk/wordnet.zip); a letter-cipher fitter that covers letters not in the examples (shift,
affine, atbash, keyword alphabets). `depth=2` gives the v1.2 behaviour.

v1.2 (Jan 1, round 3), backward-compatible: answers within about 40 s (anytime search: the best candidate so far
when time runs out); confidence discounted by description length (a long program that fits few small outputs is
likely a coincidence); more mined operations (collections/itertools/enumerate list ops, int ops generated from a
grammar, grid ops mined from numpy, symmetry repair, counting into grids, mod-k); relations ignore capitalisation;
`predict_next(..., extended=True)` adds a grammar-generated sequence library (2,235 sequences, matched up to an
affine map) and a wider search grammar (digit sum, reversal, alternating rules).

v1.1 (Jan 1) added, backward-compatible: `pool` (default on) adds the round-2 operation pools: 174 operations
mined from the Python standard library (one per distinct behaviour), 69 grid primitives (object crops, scaling,
tiling, gravity, halves combined by and/or/xor, symmetry completion, lines, holes, ...) with costs learned from
the public ARC training tasks (`data/arc_mined.json`); `ranker` (default off) ranks candidates with a learned
prior (`data/ranker.json`) instead of leave-one-out + cost; `Answer.features` lists per-candidate features.
The compose threshold is now 0.4 (tuned on generated training families).

The first-class path for any request that carries examples.

- `examples`: list of `(input, output)`; `query`: an input of the same kind.
- Values: `str`, `int`, `float`, list/tuple of scalars (list functions, "code"), grid = list of lists of ints.
  Tuples of numbers with a number output are treated as feature vectors (regression / boolean concepts).
- `skill`: optional hint, unused by version 1.0 (types decide).
- No examples and a list/tuple query of 3+ elements: the query is treated as a sequence and continued
  (`predict_next`), `kind = "sequence"`.
- `depth`: longest chain of operations the search composes (2 = two known operations, or one known operation
  plus one fitted step).

`Answer` fields:

| field | meaning |
|---|---|
| `answer` | the predicted output (same kinds as inputs; grids as lists of lists), or `None` |
| `confidence` | (LOO hits + 1) / (LOO trials + 2) for the chosen candidate |
| `refused` | `True` when the caller should not use the answer (confidence below the route's tuned threshold, or no candidate) |
| `program` | readable description, composition written right to left: `"str:upper . rel:past"` = past tense, then upper case; `fit:NAME` = a step fitted on the examples. Answers from the single-step word solver use its own names (`rel:antonym`, `label_centroid@q08`, `compose:g∘f`) |
| `kind` | `identity`, `recognize` (one known op), `compose` (known ops), `learn` (one fitted step), `compose+learn` (known ops then a fitted step), `learn+compose` (fitted step then a known op) |
| `loo` | (held-out examples reproduced, examples tried) |
| `candidates` | the best few alternatives: (program, confidence, loo, answer) |

How it decides: dynamic programming over value tuples (each state is what a partial program outputs on every
example; only the cheapest path to each state is kept), finishing from each state by reaching the targets, by a
fitted step, or by a fitted step followed by a known op whose inverse is checked on every target. Candidates
compete on leave-one-out accuracy minus a description-length cost. For word inputs it also runs the single-step
word solver (relations from hand lists, rules, Glimmer relation heads and stored relation directions; label
classifiers over weight-derived vectors) and keeps that answer unless the composition explains the examples
better.

Known operations (version 1.0): about 30 string ops, 20 word relations, 16 integer ops, 26 list ops, 13 grid
ops (`icl.compose.base_ops`, `icl.compose.word_relation_ops`). Fitters: lookup, exact affine, exact quadratic,
element-wise list maps, suffix/prefix rules, letter substitution, letter positions, labels by a surface feature,
word -> number, cell-wise grid decision lists, numeric regression chosen by LOO.

## Hooks for consolidated libraries and priors (added after icl-freeze-4; no change unless used)
- `register_ops(ops)`: add operations in the compose format `{name: (kind, fn, cost)}` (kind is `int`, `float`,
  `str`, `list` or `grid`; `fn` returns None when it does not apply) to every composition solver, now and later.
- `set_cost_overrides(costs=None, bits=None)`: `costs` maps an op name (or `"fit:<fitter>"`) to the search cost
  used instead of its own (lower = tried and preferred earlier); `bits` maps names to the description-length bits
  used in the confidence (lower = trusted with fewer examples). Pass `{}` to clear.
Both are stable across v1.x.

## Other entry points
- `predict_next(seq, search=True, threshold=0.6) -> Result`: next element of an int / letter / month sequence
  (induction over differences and ratios, known sequences, recurrence and polynomial fits, program search).
- `fit_grid(train_pairs) -> (predictor, info)`: cell-wise rule for same-shape grid pairs; `info["loo"]` is
  leave-one-pair-out (exact grids).
- `fit_function(X, y, boolean=None) -> (name, predictor, loo_score, ranking)`: numeric in-context learning; at 5
  or fewer examples it returns ridge (leave-one-out is unreliable there).
- `induction_copier(space="q08", min_cos=0.35)`: returns `f(tokens) -> (next, score, mass) | None`, a fuzzy
  induction head over tokens (case, stems, Qwen3.5-0.8B embedding cosine).
- `word_solver()`, `compose_solver(depth, words)`: the underlying solvers, cached.

## Examples (checked Dec 31)
```
solve([('hot','cold'),('big','small'),('fast','slow')], 'happy')           -> 'sad'        rel:antonym
solve([('walk','WALKED'),('jump','JUMPED'),('play','PLAYED')], 'go')      -> 'WENT'       compose:str:upper∘rel:past
solve([('dog','dax'),('cat','dax'),('apple','wug'),('banana','wug')], 'horse') -> 'dax'  label_centroid@q08
solve([('cat','catzzcatzz'),('dog','dogzzdogzz'),('box','boxzzboxzz')], 'hat') -> 'hatzzhatzz'  str:double . fit:suffix_rules
solve([(3,10),(4,17),(5,26)], 6)                                          -> 37           fit:affine . num:square
solve([((3,1,2),(9,4,1)),((5,2),(25,4))], (1,3,2))                        -> [9,4,1]      list:map_square . list:sortdesc
solve([], [3,6,12,24])                                                    -> 48           const@ratio (sequence)
```

## Cost
First word call builds the relation tables (about a minute on this machine). After that: word tasks ~1-4 s,
numbers/lists ~0.1-0.3 s, grids ~0.5-3 s per request on one busy CPU core.
