# Integration note: which module should call what

The library is plain Python + numpy (`icl/`), plus two Rust tools for the byte LM (`bytelm/`). It reads
`data/wordvec.npz` (rebuild with `python weights/extract_vectors.py`, weights only) and, for relation heads,
the tables in `nonneural-lm/mechanisms-deep/tables`. Nothing here edits another agent's files; the owners
decide whether to wire it in.

| Owner / module | Call | What it gives | Evidence (RESULTS.md) |
|---|---|---|---|
| **Shared workspace (branch `workspace`)**: any request that carries examples, in any skill | `icl.api.solve(examples, query)` (API.md, version 1.1, backward-compatible); `Answer.refused` says when not to use it | recognition, fitting, and compositions of two known or fitted steps found by DP over value tuples; words, numbers, lists, grids, bare sequences | two-step compositions on held-out op pairs: 96.5% right / 3.5% wrong vs 23.9% for one-step solving |
| PenLogic chat and learner (`penlogic/learn`, `workspace`) | `icl.api.solve(examples, query)` when a message gives example pairs ("hot -> cold, big -> small, fast -> ?", "dax=A, wug=B ...") | answer + confidence + method, or a refusal | words: 71% right / 13% wrong on held-out known relations, 81% / 4.5% on held-out made-up mappings; today's system 0% |
| PenLogic relation questions ("opposite of X", "plural of X") | `icl.words.WordOps(...).ops["rel:antonym"][0](word)` | one operation per relation answering from the hand list, then rules induced from the list, then the Glimmer head, then a stored relation direction (gated to the relation's domain) | recognition route: 96.5% precision |
| Workspace router | `icl.core.Solver` and its leave-one-out confidence | a generic "does this fit the examples I was shown" check for any list of candidate operations | LOO halves wrong answers at equal coverage (words 23% -> 13%, functions: 3-4x lower error than training-fit choice) |
| ARC-1/2 solver (branch `arc`) | `icl.grids.fit_cellwise(train_pairs)` for same-shape tasks; `info["loo"]` as a ranking signal | a decision list over 30 cell features (neighbours, rays, mirrors, object size, enclosed, ...) with copy-feature outputs | own families 91-93% exact; blind families 58% then 45% right (two rounds), so use it as one candidate among the DSL's, not alone |
| ARC-1/2 and ARC-3 (per-task numeric rules, e.g. output size from input features, next-state prediction) | `icl.numeric.select(X, y, REG_LEARNERS or BOOL_LEARNERS)` | learner chosen per task by leave-one-out among ridge, GD steps, kernels, polynomials, trees, OMP, GF(2) parity, decision lists, conjunctions | held-out families at k=20: 0.14 vs 0.42 error (regression), 0.09 vs 0.17 (boolean) |
| Maths (`penlogic-math`), sequence questions | `icl.api.predict_next(seq)`; `icl.sequences.search_program(seq)` for integer recurrences | next term, the rule found, confidence from a rolling check | 86% right / 1.6% wrong on held-out families; program search: random programs with %, //, max, min 50% -> 80% right, 15% -> 0% wrong |
| Byte LM (`nonneural-lm/ngram`, owner of bytes3) | add a word-level induction input to the mixer: `bytelm/src/bin/fuzzside.rs` is the reference implementation (exact and fuzzy modes) | the next byte of words that followed earlier matches of the previous word; also lower the mixer rate (0.006 -> 0.002) | dev text: rate alone -0.72% bits/byte, rate + exact + fuzzy word induction -1.33%; re-check on the owner's protocol |
| Anyone needing fuzzy copying over tokens | `icl.api.induction_copier()(tokens)` | next token after the best fuzzy match (case, stems, Qwen-embedding cosine >= 0.35) | 88-100% on inflected repeats, 70% on held-out synonyms, 1.7% false copies |

Rules of use:
- Keep the two thresholds separate: answers from recognised operations are reliable at any LOO score; learned
  ones need LOO support (0.43 on the words benchmark's TUNE families; `icl.api.T_LEARN`).
- With 5 or fewer examples, don't trust leave-one-out to choose between flexible learners; prefer ridge (regression).
- Every gain above came from families I wrote. The blind ARC families show how much of it can vanish on new
  kinds of task; re-measure on the owner's own held-out material before relying on it.

## Round 2 additions (v1.1)
- `icl.stdops.mined_ops()` and `icl.gridops.as_ops()` are operation pools in the compose format
  (`name -> (kind, fn, cost)`); `ComposeSolver.add_ops(...)` plugs them (or anyone's own ops) into the DP.
  The ARC-1/2 solver can reuse `icl.gridops` primitives as DSL pieces.
- Word relations for capitals and gender now use the Glimmer heads found in round 2 (`data/head_*.json`:
  capital L40H18, gender L44H16) with a validated output-domain gate.
- `icl.ranker.Ranker` is available but off by default: it did not beat leave-one-out + cost.

## Round 3 additions (v1.2)
- `icl.gridops.numpy_ops()` (33 numpy-mined grid ops), `repair_symm`, `fit_count_render`; `icl.stdops.mined_ops()`
  now also has run-length encoding, occurrence counts, index arithmetic, relative filters and grammar-generated
  int ops. All plug into `ComposeSolver.add_ops()` / the fitter table.
- `icl.sequences.build_library()` is a 2,235-sequence table generated from a grammar; `p_known_affine()`
  recognises any affine image of a window of it. The maths agent can use it for "what comes next" questions.
- `solve()` now answers within ~40 s (anytime) and discounts confidence by description length; callers with
  their own time limits should allow 45 s per call.
