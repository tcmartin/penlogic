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

## Global statistics (from `map_stats.py glimmer`, full table in `maps/stats_glimmer.md`)

1. **Every weight matrix has the same scale.** Across all 52 layers, every matrix of a given kind has the same Frobenius norm to within 0.5% (`attn_v` 8.06-8.19, `attn_q` 32.20-32.28, MLP matrices 70.9-71.0). In all of them the root-mean-square entry is 0.0062, which is 1/(2·√6656). The model was trained with its weights held at a fixed size. So how strongly a layer acts is set only by its norm vectors, mainly the post-norms. Qwen3.5-0.8B has nothing like this: its matrix norms vary by up to 2× between layers. **Solid.**
2. **Write strength rises steadily with depth.** The mean post-MLP norm weight grows from 0.69 (layer 0) to 0.9 (layers 2-15), 1.3-1.4 (layers 20-40), and 1.5-3.3 (layers 41-51). The post-attention norm grows from 0.53 to 1.93. The last eight layers write two to four times harder than the first ones. **Solid.**
3. **Early layers read the token; so do the last global layers.** How much of a value matrix's energy lies in the top-64 directions of the token embedding, relative to chance: layer 0 13×, layer 1 5.5×, layer 2 2.5×, layer 4 2.0×, then about 1× (or below) from layer 6 to 42. It rises again in the late global layers: layer 43 3.2×, 47 3.6×, 51 3.9×, and in layers 44, 49 and 50 (1.7-2.5×). The MLP up matrices read token directions only in layers 0-1 (2.2-2.3×). **Solid as a weight statistic.** Hypothesis: late global layers read source tokens directly (copying earlier tokens into the prediction), as the 0.8B's induction heads do.
4. **Only the last layers write into the output head's main directions.** Attention outputs reach 1.1× chance at layers 34-40, then 1.27-1.8× in layers 41-51. Late MLPs (layers 41-50) do the opposite: they write *less* than chance into the top unembedding directions (0.77-0.94×). Only the last MLP (layer 51) is above chance (1.32×). **Solid as a statistic.** Hypothesis: late MLPs reshape the residual away from the dominant output directions (calibration or suppression), while late attention writes candidate tokens.
5. **Input and output token spaces are unrelated.** The top-64 directions of the embedding and of the output head overlap at chance (0.0087 against 0.0096), and a token's input and output vectors have median cosine 0.02. The same holds in Qwen4 (0.031 against chance 0.031). Only the tied 0.8B shares one space. **Solid.**
6. **Stable ranks grow with depth.** The MLP down matrices' stable rank grows from 33-45 in layers 0-5 to 250-660 in layers 25-50; attention outputs from 30-60 to 100-250. Early layers write into few directions; late layers write into many.

## Does the token survive in the residual stream?

This decides whether any part of Glimmer can be read through raw embeddings. The raw embedding rows have RMS 0.063, which is 3-7× larger than in the Qwen models (0.0088 for Qwen4, 0.019 for the 0.8B). Each sublayer write has RMS about equal to its post-norm weight (0.5-3.3), because the sublayer output is RMS-normalised before that weight is applied.

- If the embedding enters unscaled, the first two writes already reduce the token's share of the residual to a cosine of about 0.07, as in the 0.8B (measured there: 0.11 after layer 0).
- If Glimmer multiplies the embedding by √6656 on input, as Gemma-family models with this sandwich-norm and soft-cap design do, the cosine stays about 0.98 after layer 0, 0.89 after layer 5, 0.74 after layer 15, and still 0.37 at the top (assuming writes are mutually orthogonal).

The GGUF does not record which applies. The reader statistics point to the second case: value matrices in layers 1-4 read the embedding's main directions at 2-5× chance, which would be pointless if the token had been wiped out at layer 0. In the 0.8B, where the probe showed the token is wiped out, no reader after layer 0 shows this. **Hypothesis, moderately supported.** If it holds, early and middle Glimmer heads can be read through raw embeddings far more safely than any Qwen4 component.

## Hypothesis for the whole

Glimmer keeps the token in the residual stream for many layers and adds to it gently in the early layers: small post-norm weights and low-rank writes. The first ~5 layers read the token directly. The middle 30 layers build context in a high-rank space that is unrelated to both the input and the output token spaces. The last ~10 layers write hard, with attention reading source tokens and writing into the output head's directions. Training at fixed weight size means the norm vectors are the whole "volume control" of the network.
