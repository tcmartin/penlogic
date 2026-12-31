# What the deeper layers of Qwen4-35B-A3B and Muse Glimmer 1.5 compute, read from their weights

Date: 2026-12-31. Weights only, on the CPU, except one logged CPU probe of Qwen3.5-0.8B
(`jobs/probe_log.tsv`). No model was run on the GPU and no model was benchmarked.

Read the system maps first; this file states the conclusions and the evidence for them.

- [`MAP-qwen4-35b-a3b.md`](MAP-qwen4-35b-a3b.md)
- [`MAP-muse-glimmer-1.5-30b.md`](MAP-muse-glimmer-1.5-30b.md) (with its dflash drafter)
- [`MAP-qwen3.5-0.8b.md`](MAP-qwen3.5-0.8b.md) (reference)
- Per-layer tables: `maps/stats_*.md`

Labels: **Solid** means the evidence would be hard to explain any other way. **Supported** means one
consistent line of evidence. **Speculative** means a hypothesis worth testing.

## 1. Why reading pieces through the raw embedding fails, and where it can still work

The code agent read Qwen4's experts and heads through raw token embeddings and got noise. The maps
explain why, and they show which pieces can be read safely.

- **In Qwen-family models the token vector is gone after layer 0. Solid (0.8B, measured).** A logged
  CPU probe of Qwen3.5-0.8B on 600 WikiText-103 validation tokens (`probe_q08_states.py`) found that the
  residual entering layer 1 has cosine 0.11 with the current token's own embedding, and 0.03 or less
  from layer 3 on. A neuron's activation computed from the raw embedding correlates with its real
  activation at median 0.03 even in layer 0, and at about 0 from layer 1 on. The top-20 firing neurons
  overlap by 0-2%. Reading MLP keys through raw embeddings is meaningless in this model.
- **Qwen4 is the same or worse. Supported.** Its raw embedding rows are smaller still (RMS 0.0088,
  against 0.019 in the 0.8B), and after layer 0 no mixer or router reads the embedding's main
  directions much above chance (`maps/stats_qwen4.md`). On top of that it has four residual branches.
- **Glimmer probably keeps the token for many layers. Supported, not proven.** Its raw embedding rows
  are 3-7 times larger (RMS 0.063). If, as in Gemma-family models, it scales the embedding by √d on
  input, the token's cosine with the residual is still about 0.89 after layer 5 and 0.74 after layer 15.
  The value matrices of layers 1-4 read the embedding's main directions at 2-5× chance; that would be
  pointless if the token were gone. The GGUF does not record the input scaling, so this stays a
  supported hypothesis.
- **What can be read exactly without running anything:** (a) components whose input is token ids by
  construction: Qwen4's hashed n-gram memory and Glimmer's drafter selector; (b) the output side of the
  last layers, which write into the output head's main directions (Glimmer layers 41-51, Qwen4's
  shared experts in layers 25-39); (c) heads whose value matrices read token directions, which the maps
  locate in the first ~5 layers and in the last global layers (Glimmer 43, 47, 51; Qwen4 39).

## 2. Qwen4's hashed n-gram memory

Qwen4 has a 20-billion-value table, `per_layer_token_embd` (160,003,584 rows × 128), read once at layer 1.

- **The hash is decoded. Solid for bigrams, supported for trigrams.** `engram_probe.py` guessed
  `row = head_offset[j] + ((t_i·m0) XOR (t_{i-1}·m1) [XOR (t_{i-2}·m2)]) mod head_size[j]` on raw token ids,
  using the multipliers and prime head sizes stored in the GGUF. Rows hit by the 3,000 most frequent real
  trigrams have median norm 3.17-3.34 in **all 8** bigram heads, against 2.76-2.78 for the same tokens
  in random order and for random rows. All 8 trigram heads show a smaller lift of the same sign
  (2.84-2.85 against 2.77-2.78). With a wrong hash, there would be no lift. A second check
  (`engram_idcheck.py`) rules out hashing of normalised ("compressed") token ids, which would line up
  with raw ids only for low ids: among the 2,000 most frequent bigrams the lift is present whatever the
  token ids (median 2.86 when both ids are below 1,000; 2.87 for 1,000-9,999; 2.88 for 10,000-49,999;
  2.96 above 50,000).
- **The memory does not vote for the next token directly. Solid (direct path).** Sent through
  `ple_value` and read through the output head, the memory of 4,000 frequent contexts ranks the
  corpus's most common next token at median 2,288 of 12,000 (2,810 with the vectors shuffled). It is
  input for later layers.
- **It groups contexts that predict alike, but only frequent ones. Solid.** Among the 4,000 frequent
  contexts, a context's nearest neighbour by memory vector has a next-token distribution with cosine
  0.51 to its own, against 0.10 for a random pair (", where" ~ ", which" ~ ", when"; " as a" ~ " as an").
  For contexts from the test text, which are mostly rarer, the neighbours are noise ("his| challenger" →
  "August|", "Builders"). Row norms say the same (`engram_rare.py`, 4,000 random test bigrams): median
  2.76-2.78 for bigrams seen 0-99 times in 60M enwiki tokens, which equals random rows; 2.80 for 100-999;
  2.82 for 1,000 or more; 3.2 only for the very top contexts. Only the most frequent n-grams have
  rows that stand out, and with about 10M rows per head, rarer ones share rows with many others.
- **As a smoothing table it helps a little, less than plain embeddings.** See section 5.

## 3. Glimmer

- **The map predicted where token-level heads would be, and the heads are there. Solid.** The map
  marks the late global layers as the only place where value matrices read token directions (3-7×
  chance) and attention outputs write into the output head's directions (2.8-5.4×). Reading every head's
  OV circuit (`ov_heads.py glimmer`, 1,664 heads, 12,000 tokens) finds copy heads only in layers 38-51
  (best z 5.0 at L43H14, 4.8 at L50H11), suppression heads in the same layers (L51H22 z −7.3), and all
  23 heads with hit@10 ≥ 0.8 on any of 16 relations in layers 35-51. Layers 0-34 have none.
- **Some late heads apply one named relation. Solid on held-out pairs (see the table below).** L40H27
  maps countries to capitals and adjectives; L44H16 maps a month, number word, ordinal or digit to the
  next one and a word to its antonym, with almost no morphology (relation hit@10 1.0, morphology 0.02);
  L51H27 makes plurals; L47H9 past tenses; L51H18 capitalises. The 0.8B has no such specialists: its
  relation hits all come from general copy heads that copy a word's family.
- **Concept-copy heads.** L43 and L50 copy a word's family rather than the exact token: " king" →
  royal, King, kingdom, queen, crown; " three" → triple, third, 3, Three, trio.
- **Early layers are tight low-rank pipelines.** Attention outputs in layers 0-7 write into their own
  MLP's gate at up to 265× chance. Write strength (post-norm gain) is lowest there and rises 3-5×
  towards the top.
- **The drafter's token-pair selector is not a bigram table. Solid.** `selector_predecessor[a] ·
  selector_successor[b]` ranks the true next token at median 7,800 of 12,000 on real enwiki bigrams,
  worse than chance. It is a re-ranker of the drafter's candidates. Its predecessor vectors alone form a
  clean rank-256 word-class space (" of" ~ via, for, from, among, in; " born" ~ built, signed,
  commissioned; " (" ~ [, —, ‘).
- **Weights held at a fixed size. Solid.** Every matrix of a kind has the same Frobenius norm across all
  52 layers (RMS entry 1/(2√d)); the norm vectors alone set each layer's strength.

**Relation heads on held-out pairs** (`relation_tables.py`). For each relation the head is chosen on the
even-numbered pairs among all 544 heads of layers 35-51 and scored on the odd-numbered pairs only.
Ranks are over all 12,000 subset tokens, including the source token itself, so hit@1 is strict (a head
that also copies its input loses hit@1 to the input, as L40H27 does: " France" → " France" 13.7,
" French" 13.5, " Paris" 9.2). The relation lists are small for some relations (4-12 held-out pairs).

| Relation | Head picked on even pairs | Odd (held-out) pairs | hit@1 | hit@10 | Table (head picked on all pairs) | Table bytes |
|---|---|---:|---:|---:|---|---:|
| country → capital | L40H27 | 12 | 0.00 | 0.83 | `glimmer_head_L40H27.npz` | 286,658 |
| capital → country | L40H27 | 12 | 0.00 | 0.92 | `glimmer_head_L40H27.npz` | 286,658 |
| country → adjective | L40H27 | 25 | 0.64 | 1.00 | `glimmer_head_L40H27.npz` | 286,658 |
| adjective → country | L50H12 | 25 | 0.20 | 1.00 | `glimmer_head_L50H12.npz` | 352,375 |
| month → next month | L44H16 | 5 | 0.20 | 1.00 | `glimmer_head_L44H16.npz` | 205,210 |
| number word → next | L44H16 | 5 | 0.20 | 1.00 | `glimmer_head_L44H16.npz` | 205,210 |
| ordinal → next | L44H16 | 4 | 1.00 | 1.00 | `glimmer_head_L43H13.npz` | 313,686 |
| digit → next digit | L44H16 | 4 | 0.00 | 1.00 | `glimmer_head_L44H16.npz` | 205,210 |
| word → antonym | L44H16 | 32 | 0.66 | 0.91 | `glimmer_head_L44H16.npz` | 205,210 |
| singular → plural | L51H27 | 150 | 0.94 | 0.99 | `glimmer_head_L51H27.npz` | 344,976 |
| plural → singular | L43H14 | 150 | 0.60 | 0.91 | `glimmer_head_L50H11.npz` | 254,138 |
| verb → past tense (-ed) | L47H9 | 130 | 0.94 | 1.00 | `glimmer_head_L47H9.npz` | 334,756 |
| verb → -ing form | L51H19 | 108 | 0.85 | 0.98 | `glimmer_head_L51H19.npz` | 330,712 |
| word → Capitalised | L51H18 | 150 | 0.91 | 0.99 | `glimmer_head_L51H18.npz` | 348,473 |
| Capitalised → lowercase | L50H11 | 150 | 0.33 | 0.77 | `glimmer_head_L50H11.npz` | 254,138 |
| " word" → "word" | L51H21 | 81 | 0.83 | 1.00 | `glimmer_head_L51H21.npz` | 344,554 |

Each `glimmer_head_*.npz` maps every one of the 12,000 subset tokens whose best target has row z ≥ 5
to its top 5 targets (src, dst, w, z). The heads are specialists, so a row for an out-of-domain source
is junk (the plural head maps " France" to " Frances"); a user of the table must apply it only to
sources of the right kind, or demand a high z. Examples from `L44H16`: " three" → " fourth" 19.2,
"4" 11.1, " four" 10.4; " first" → " second" 25.1; " good" → " bad" 16.8; " January" → " February" 9.6;
" king" → " queen" 7.4. From `L47H9`: " walk" → " walked" 15.3; " run" → " ran" 11.2.

## 4. What the bigger models have that the 0.8B lacks

From the three maps, side by side:

| Design feature | Qwen3.5-0.8B | Qwen4-35B-A3B | Glimmer 1.5 30B |
|---|---|---|---|
| Token-level memory beyond the embedding | none | hashed bigram and trigram memory, 20B values, at layer 1 | none (but a rank-256 token-class table in its drafter) |
| Residual stream | one stream, 1024 | four gated branches of 2048, mixed through a rank-256 bottleneck | one stream, 6656, sandwich norms |
| Does the token survive in the residual? | no: cosine 0.11 after layer 0 (measured) | probably not (tiny embedding) | probably yes for 10-20 layers (supported, not proven) |
| Context mixing | 18 DeltaNet + 6 full attention | 30 DeltaNet + 10 sparse attention with an indexer | 39 sliding-window (2048) + 13 global attention layers |
| MLP | dense | 256 experts, top-8, plus a shared expert | dense, 3× wider than d |
| Weight scale | free | experts nearly equal in size | every matrix held at RMS 1/(2√d) |
| Who writes the answer | late attention (L15, L19) and the last MLP | shared expert in the last third (up to 2.7× chance) and the last attention layer | attention in layers 41-51 (up to 1.8×) and the last MLP |
| Late layers reading source tokens | weak (L23 value matrix 1.2×) | layer 39 (1.8×) | layers 43, 47, 51 (3.2-3.9×) |
| Input and output token spaces | tied (same matrix) | unrelated (chance overlap) | unrelated (chance overlap) |

What the larger designs add, in order of how directly a non-neural system could use it:
1. **An explicit n-gram memory (Qwen4).** It is a learned vector for each hashed bigram and trigram.
   It is exactly the kind of object a non-neural system can look up, and it is decoded here. But its
   knowledge is in a form meant for later layers; on its own it is a similarity space for frequent
   contexts (section 2).
2. **Late attention that reads tokens and writes answers (Glimmer, more weakly Qwen4).** These heads
   map a source token to output tokens, so they can be turned into tables (section 3).
3. **A division of labour by depth that the small model lacks.** Glimmer's post-norm gains rise 3-5×
   from the first to the last layer; Qwen4 hands the output role to the shared expert and to one
   residual branch. The 0.8B shows only a weak version (late attention 1.2-1.3×).

## 5. Tables and the measured effect

(PLACEHOLDER)

## 6. Limits

- **No forward pass of Qwen4 or Glimmer.** Every statement about what a deep component receives is
  inferred from weight statistics and from the 0.8B probe. The Glimmer token-survival argument rests on
  an input scaling the GGUF does not record.
- **Qwen4's branch formulas are unknown.** The GGUF fixes the sizes of the hyper-connection matrices,
  not how they combine branches. The branch-role statements in its map are energy statistics only.
- **Quantised weights.** Qwen4 is IQ4_XS/Q4_K/Q5_K/Q8_0, Glimmer Q4_K, the n-gram table IQ4_NL
  (relative row error about 7.6% according to the model card). Norm and rank statistics are robust to
  this; fine distinctions between individual rows are not.
- **Token subsets.** Head and table analyses use the 12,000 most frequent tokens shared by both
  vocabularies (92.7% of WikiText-103 training tokens). Rare tokens and code-specific tokens are mostly
  outside it.
- **"Out×" and "tok×" use the top 64 principal directions** of the output head and embedding. A writer can
  matter for prediction through other directions; these numbers show alignment, not importance.
- **Expert statistics sample every 8th expert** (32 of 256 per layer); router statistics apply routers to
  raw tokens, which the probe shows is not what middle layers see.
- **The language-model test is one 274 KB held-out slice** of December 2026 Wikipedia, with a trigram
  baseline trained on 97M tokens of older Wikipedia plus online components. A stronger baseline (longer
  n-grams, the existing byte-level mixer) would likely shrink the gains further.

## 7. What to try next

1. **Get the two missing formulas.** Glimmer's input scaling and Qwen4's branch mixing are in
   the llama.cpp source (for Glimmer, the checkout pinned in `~/Projects/muse-glimmer-15-rtx3090/Dockerfile`; for Qwen4, ggml-org/llama.cpp PR #33626). Reading that source, not running
   anything, would turn several "supported" items into "solid" and let the branch map be exact.
2. **Read Qwen4's late shared experts through the right input.** With the branch formulas, the shared
   experts of layers 30-39, which write 1.5-2.7× chance into the output head's directions, are the best
   remaining candidate for code-usable "facts".
3. **If token-level tables keep giving ~0.5%, stop expecting static tables to transfer prediction
   skill.** The maps show why: what the big models know about the next token is assembled in context, in
   high-rank middle layers whose inputs are not tokens. What can be read statically is mainly
   similarity structure (which tokens and contexts behave alike), and an n-gram model trained on 97M
   tokens already has most of that for frequent words. Distilling the models' outputs on text (allowed
   only with Trevor's sign-off, since it means running them) is the direct way to transfer more.
4. **Use the similarity tables where the corpus is thin.** The gains concentrate on contexts the n-gram
   model has not seen. Code tasks and rare names are where PenLogic's own data is thinnest, so the
   embedding- and memory-based neighbour tables are worth testing there.
