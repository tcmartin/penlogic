# System map: Muse Glimmer 1.5 30B (and its dflash drafter)

Files: `/srv/ai/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (architecture `muse-glimmer`,
731 tensors, size label 28B) and `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (architecture `dflash`, 81 tensors, 2.8B).
Per-layer numbers: [`maps/stats_glimmer.md`](maps/stats_glimmer.md).

## Shape of the main network

| Part | Tensors (numpy order, out × in) | Notes |
|---|---|---|
| Token embedding | `token_embd` 202,048 × 6656 (Q4_K) | Vocabulary of 202,048 byte-level BPE tokens (`inkling2` pre-tokenizer; the size matches Llama 4's vocabulary). |
| Output head | `output.weight` 202,048 × 6656, `output_norm` 6656 | **Not tied.** Final logit soft-cap 20 and logit scale 0.196. |
| 52 layers, all dense | per layer: `attn_norm`, `attn_q` 4096 × 6656, `attn_k`/`attn_v` 256 × 6656, `attn_gate` 4096 × 6656, `attn_output` 6656 × 4096, q/k norms (128), `post_attention_norm`; `ffn_norm`, `ffn_gate`/`ffn_up` 19,968 × 6656, `ffn_down` 6656 × 19,968, `post_ffw_norm` | 32 query heads and 2 KV heads (16 query heads share each KV head), head size 128. Every head has a sigmoid output gate computed from the current token's residual (`attn_gate`). GeGLU MLP, 19,968 wide. |
| Attention pattern | 3 sliding-window layers (window 2048) then 1 global layer, repeated: global at 3, 7, 11, …, 51 | 13 global layers, 39 local. Rotary base 500,000. |
| Norms | "sandwich": RMSNorm before and after each sublayer | The post-norm weights (`post_attention_norm`, `post_ffw_norm`) set how strongly each sublayer writes into the residual; they are read directly from the weights in the stats table. |

There are no experts, no linear attention and no hyper-connections. Every layer has the same shape.

## The dflash drafter

A 5-layer, **non-causal** transformer that drafts 16 tokens at once for speculative decoding (`dflash.block_size` 16).

| Part | Tensors | Notes |
|---|---|---|
| Input fusion | `fc` 6656 × 33,280 | Takes the main model's hidden states from layers 2, 14, 26, 38 and 50 (`dflash.target_layers`), concatenated (5 × 6656). |
| 5 blocks | attention (32 query / 8 KV heads × 128), GeGLU MLP 19,968, plus `attn_conv_proj`/`ffn_conv_proj` 1664 × 6656 and `*_conv_base` (kernel 2, group 16) | Short convolutions inside the block. |
| Token-pair selector | `selector_predecessor` 202,048 × 256, `selector_successor` 202,048 × 256, `selector_hidden` 256 × 6656; rank 256, top-k 16 | A rank-256 score for "token b follows token a" plus a term from the hidden state. Its inputs are token ids, so it can be read without running anything. |
| Embedding and head | none of its own | Uses the main model's embedding and output head. |

## Data flow

token id → embedding (6656) → 52 × [x += post_norm(attn(pre_norm(x))); x += post_norm(MLP(pre_norm(x)))] → output_norm → output.weight → soft-capped logits.
The drafter reads layers 2, 14, 26, 38, 50 of that stream, fuses them, runs 5 bidirectional blocks over a 16-token block, and proposes tokens; its selector ranks next-token candidates by the previous token.

(Global statistics and stage roles: added after `map_stats.py glimmer` finished.)
