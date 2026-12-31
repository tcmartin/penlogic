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
Rows hit by the 3,000 most frequent real trigrams of English Wikipedia have median norm 3.17-3.34 in **every one** of the 8 bigram heads, against 2.76-2.78 for rows hit by the same tokens in random order and for uniformly random rows. The 8 trigram heads show a smaller lift of the same sign in every head (2.84-2.85 against 2.77-2.78). A wrong hash would give no lift at all. **Solid** for the bigram heads; the trigram heads are consistent with the guess but weaker, perhaps because trigram rows are shared by many more n-grams.

So Qwen4 stores a learned 2048-wide vector for every (hashed) bigram and trigram. This is the one component whose input is known exactly without running the model.

`engram_readout.py` asked whether that vector, sent through `ple_value` and read straight through `output.weight`, votes for the next token. It barely does: for 4,000 frequent contexts, the corpus's most common next token has median rank 2,288 of 12,000 (2,810 with the vectors shuffled between contexts); hit@10 is 2.2% against 2.0%. The memory is a feature for later layers, not a direct vote. **Solid** (static direct path only).

(Router, expert, branch and DeltaNet statistics: see the sections added after `map_stats.py qwen4` finished.)
