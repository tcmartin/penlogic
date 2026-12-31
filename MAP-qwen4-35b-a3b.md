# System map: Qwen4-35B-A3B

File: `/srv/ai/models/qwen4-35b-a3b/UD-IQ4_XS/` (two shards; the second holds only the n-gram table).
Architecture name in the GGUF: `qwen4exp`. Official summary: `/srv/ai/models/qwen4-35b-a3b/README.md`.
Per-layer numbers: [`maps/stats_qwen4.md`](maps/stats_qwen4.md).

## Shape of the network

| Part | Tensors (numpy order, out × in) | Notes |
|---|---|---|
| Token embedding | `token_embd` 248,320 × 2048 (Q5_K) | Same vocabulary as Qwen3.5 (248,070 of 248,320 strings identical; the rest are special tokens). |
| Output head | `output.weight` 248,320 × 2048 (Q6_K) | **Not tied** to the embedding. |
| Hashed n-gram memory ("engram") | `per_layer_token_embd` 160,003,584 × 128 (IQ4_NL, 11.5 GB) | 16 hash heads of about 10M rows each: heads 0-7 for bigrams, 8-15 for trigrams. Read once, at layer 1. |
| N-gram memory projections (layer 1 only) | `ple_value` 2048 × 2048, `ple_key` 8192 × 2048, `ple_conv1d` 4 taps × 8192, norms for query, key and conv | The 16 rows (16 × 128 = 2048) are concatenated, projected to a value (added to the residual) and to one key per residual branch (compared with the hidden state to gate it). |
| 4 residual branches ("gated residual", hyper-connections) | per sublayer: `hc_*_norm` 8192, `hc_*_down_inject` 260 × 8192, `hc_*_up` 8192 × 256; at the output `output_hc_norm`, `output_hc_down` 256 × 8192, `output_hc_up` 8192 × 256 | The residual is 4 × 2048 = 8192 wide. A 256-wide bottleneck plus 4 extra outputs is computed from the normalised 8192-vector before each sublayer. There is no ordinary per-layer RMSNorm. |
| 30 Gated DeltaNet layers (all except 3, 7, …, 39) | `attn_qkv_gate` 12,288 × 2048 (q 16×128, k 16×128, v 32×128, output gate 32×128), `ssm_beta_alpha` 64 × 2048, `ssm_conv1d` 4 taps × 8192, `ssm_a` 32, `ssm_dt` 32, `ssm_norm` 128, `ssm_out` 2048 × 4096 | Linear attention, 16 query/key heads and 32 value heads. |
| 10 sparse-attention layers (3, 7, …, 39) | `attn_q` 8192 × 2048 (16 heads × 256, query + output gate), `attn_k`/`attn_v` 512 × 2048 (2 KV heads × 256), `attn_output` 2048 × 4096, q/k norms; `indexer.q_proj` 512 × 2048, `indexer.k_proj` 128 × 2048 | "Qwen Sparse Attention": a small indexer (4 query heads × 128, one shared key) picks up to 2048 earlier tokens (512 blocks, compress ratio 4); the main heads attend only to those. Rotary on 64 of 256 dims. |
| MoE in all 40 layers | router `ffn_gate_inp` 256 × 2048 (F32); 256 experts with `ffn_gate_exps`/`ffn_up_exps` 256 × 512 × 2048 and `ffn_down_exps` 256 × 2048 × 512; shared expert (512 wide) with a scalar gate `ffn_gate_inp_shexp` 2048 | Top-8 routed + 1 shared expert per token. |
| MTP block (layer 40) | sparse attention + MoE + `nextn.eh_proj` 2048 × 4096 and its own branch head (`nextn.hc_head_*`) | Multi-token prediction for speculative decoding; not part of the 40-layer forward pass. |

Layer pattern: 10 × (3 × (Gated DeltaNet → MoE) → 1 × (sparse attention → MoE)), plus the n-gram memory at layer 1.

## Data flow (as far as the weights show it)

token id → embedding (2048) → copied into 4 branches (8192) → for each sublayer: normalise the 8192-vector, compute a 256-wide code and 4 extra numbers, run the sublayer on a 2048-wide input, write its output back into the branches with weights, and update the branches through the 256-wide code → at the end, the output branch head (`output_hc_*`) merges the 4 branches into one 2048 vector → `output.weight` → logits.

At layer 1, the n-gram memory adds, for the current position, a vector looked up by hashing the last 2 and last 3 token ids. The exact branch-merging formulas are not in the GGUF; the shapes above fix their sizes only. Statements about how branches are read and written come from the energy tables in `maps/stats_qwen4.md` and are hypotheses.

## The n-gram memory: hash confirmed from the weights

`engram_probe.py` tested a guessed hash: for the n-gram ending at token t_i,
`mix = (t_i·m0) XOR (t_{i-1}·m1) [XOR (t_{i-2}·m2)]`, row = `head_offset[j] + mix mod head_size[j]`, using the three odd multipliers and 16 prime head sizes stored in the GGUF metadata, on raw token ids.
Rows hit by the 3,000 most frequent real trigrams of English Wikipedia have median norm 3.17-3.34 in **every one** of the 8 bigram heads, against 2.76-2.78 for rows hit by the same tokens in random order and for uniformly random rows. The 8 trigram heads show a smaller lift of the same sign in every head (2.84-2.85 against 2.77-2.78). A wrong hash would give no lift at all. The lift is present for bigrams of low and high token ids alike (`engram_idcheck.py`: median 2.86-2.96 across id ranges for the 2,000 most frequent bigrams), so the model hashes raw token ids, not normalised ones. But only frequent n-grams stand out: test-text bigrams seen fewer than 100 times in 60M enwiki tokens have rows with random-level norms (2.76-2.78; `engram_rare.py`). **Solid** for the bigram heads; the trigram heads are consistent with the guess but weaker, perhaps because trigram rows are shared by many more n-grams.

So Qwen4 stores a learned 2048-wide vector for every (hashed) bigram and trigram. This is the one component whose input is known exactly without running the model.

`engram_readout.py` asked whether that vector, sent through `ple_value` and read straight through `output.weight`, votes for the next token. It barely does: for 4,000 frequent contexts, the corpus's most common next token has median rank 2,288 of 12,000 (2,810 with the vectors shuffled between contexts); hit@10 is 2.2% against 2.0%. The memory is a feature for later layers, not a direct vote. **Solid** (static direct path only).

## Global statistics (from `map_stats.py qwen4`, full table in `maps/stats_qwen4.md`)

Expert statistics use every 8th expert (32 of 256 per layer). Router statistics apply the router to the
normalised raw embeddings of the 12,000 most frequent shared tokens, weighted by frequency. That is what a
router would see if its input were the token itself, which the 0.8B probe shows is far from true in
middle layers, so read those columns as "how the router treats token identity", not as real usage.

1. **Embedding and output spaces are unrelated**, as in Glimmer: the top-64 directions overlap at exactly chance (0.031), and a token's input and output vectors have median cosine 0.01. Raw embedding rows are tiny (RMS 0.0088, against 0.063 in Glimmer and 0.019 in the 0.8B). **Solid.**
2. **The first DeltaNet layer reads the token; almost nothing else does until the end.** Layer 0's `attn_qkv_gate` reads the embedding's top directions at 3.6× chance. Later mixers sit at 0.85-1.15×, until layer 39's attention (1.81×), the last attention layer of the main stack. Glimmer shows the same shape: token reading at the start and in the last global layers. **Solid as a statistic.**
3. **Shared experts become output writers in the last third; routed experts do not.** The shared expert's down matrix writes into the output head's top directions at about 1.0-1.1× chance through layer 24, then 1.2-1.5× (layers 25-33), 1.7-2.0× (34-38) and 2.7× at layer 39. Routed experts stay at 0.92-1.05× until layers 39-40 (1.19-1.27×). Hypothesis: in the last third the always-on shared expert carries the "write the answer" role, while routed experts keep working on features. **Solid statistic; role speculative.**
4. **Routers read token directions a little above chance at every depth** (1.1-1.5×; layer 7 is the exception at 0.94). With token identity lost from the residual (if Qwen4 behaves like the 0.8B), this suggests that some residual branch keeps a token-like component. See item 7. **Speculative.**
5. **Router behaviour on raw tokens:** usage entropy is 6.1-7.3 bits out of 8 in most layers, so token identity alone spreads tokens over most experts. It is lowest at layer 35 (4.9 bits; one expert takes 10.8% of the routing on raw tokens) and layer 28 (5.8 bits). Adjacent layers' routers become more alike with depth: the median best-match cosine between a router row and the previous layer's rows rises from 0.30 (layer 1) to 0.65-0.75 (layers 20-38). Hypothesis: deep layers form expert chains that pass the same kind of token along. The MTP block's router (layer 40) is unlike layer 39's (0.16). **Solid statistic; chains speculative.**
6. **Every expert has the same size.** Expert matrices have almost identical Frobenius norms (coefficient of variation 0.01-0.07), rising slowly from 26.8 (layer 0) to 30 (layer 39). Glimmer's matrices are norm-constrained even more strictly. **Solid.**
7. **The four residual branches split roles with depth.** Layer 0 treats all four branches the same (every energy split is 0.25/0.25/0.25/0.25). From layer 1 on they differ. The four extra outputs of each attention-side `down_inject` (one per branch, by the shapes) read mostly branches 0 and 3 in layers 7-15, and mostly branch 1 in layers 26-36 (0.6-0.84 of their energy at layers 31-36). The output head's branch merger reads branches 1 and 3 four times more than branches 0 and 2 (down-projection energy 1537 and 2091 against 396 and 402). Hypothesis: branch 1 (and 3) carry the prediction being built in the last third, and branches 0 and 2 carry context features that the output reads less. **Statistic solid; roles speculative**, because the branch formulas are not in the GGUF.
8. **DeltaNet memories span every time scale in every layer.** Each layer has heads that forget at once (decay about 0 with zero input) and heads that keep thousands of tokens (decay 0.9999 or more); medians run from 0.69 (layer 0) to 0.998 (layer 36). The 0.8B has the same design.

## Wiring

`composition.py qwen4` (mixers, shared experts and routers; routed experts left out to bound run time;
1 = chance; the branch mixing is ignored, so these are alignments in the 2048-wide sublayer space):

- **Shared experts talk to later routers.** The strongest links in the whole model run from shared-expert
  outputs into routers. Layer 14's shared expert writes into the routers of layers 16-28 at 12-21×
  chance (L14 → L25 21.5×, → L26 21.4×, → L21 20.6×). Layer 14's shared expert is also the one reader
  in the middle of the network that reads token-embedding directions strongly (3.0× chance), it has
  a low stable rank (38-42), and layer 14's router has lower usage entropy than its neighbours. Late shared
  experts do the same over short range (L36/L37 → routers of L37-39 at 16-17×). **Solid as wiring;**
  hypothesis: layer 14's shared expert computes a compact token-type code that steers expert choice
  across the middle third of the network.
- **The output side is the late shared experts.** The writers most aligned with the output head are the
  shared experts of layers 39 (3.8×), 36-38 (2.4-2.5×) and 30-35 (1.7-1.9×), then layer 39's attention
  (2.1×). This agrees with the per-layer table.
- **Token readers:** layer 0's DeltaNet (8.0×), layer 14's shared expert (3.0×), layer 39's attention
  values (2.4×), and the routers of several layers (1.6-1.8×).

## Attention heads, read where the map says they can be read

`ov_heads.py qwen4` read all 160 heads of the 10 sparse-attention layers through raw embedding → value →
output → output head, ignoring the branch mixing (there is no per-layer norm to fold in). The map says
only late layers can be read this way: layer 27 is the first whose value matrix reads token directions
and whose output writes into the output head's directions above chance (1.26× and 1.10×), and layer 39
is the strongest (1.81× and 1.36×).

- **Layers 3-23: nothing.** Best copy z-score per layer 0.09-0.38, and no relation above 0.1 hit@10. This
  is what the code agent saw. **Solid** (as a direct-path reading).
- **Layers 27, 35, 39: copy and suppression heads.** L39H4 copy z 7.1, L39H5 6.9, L27H8 6.3, L35H12 4.4,
  L27H13 4.4; suppression L39H1 −6.6, L27H9 −6.5, L27H11 −6.4, L27H14 −6.2. **Solid.**
- **They copy word families, not named relations.** The copy heads hit morphology (plural 0.98,
  capitalise 1.0, past tense 0.88 hit@10) and country ↔ adjective (0.67-0.84), but not country → capital
  (0.04), antonyms (0.19) or "next month" (0.27). Glimmer has dedicated heads for each of those
  (0.83-1.0). Either Qwen4 does such mappings elsewhere (experts, the branches), or the direct reading
  misses them because it skips the branch mixing. **Supported.**

## Hypothesis for the whole

Qwen4 enters with a tiny token vector, copies it into four branches, and at once adds two kinds of
context: layer 0's DeltaNet (which reads the token strongly) and, at layer 1, the hashed n-gram memory
(a learned vector for the last two and three tokens). From then on, the token's identity is probably
carried as part of contextual features, not as the raw embedding. A reading through raw embeddings misses
that. The routers still see a token-like component, perhaps through one branch. In the last third,
branch 1 dominates the write decisions, the shared expert writes directly into the output head's main
directions, and the last attention layer reads source tokens, much as Glimmer's last global layers do.
The parts that can be read exactly without a forward pass are the n-gram memory (its input is known) and
the output side of the last layers. The wiring adds two pieces: layer 14's shared expert, which reads
token directions, broadcasts into the routers of the middle third, and the last four attention layers
(27, 31, 35, 39) hold copy and suppression heads for word families, but no heads that apply a named
relation the way Glimmer's late heads do.
