# System map: Qwen3.5-0.8B (reference model)

File: `/home/trevor/Projects/Research/no-neural-bbh/gguf/qwen3.5-0.8b-bf16.gguf` (BF16, 335 tensors).
Per-layer numbers: [`maps/stats_q08.md`](maps/stats_q08.md). Earlier run-the-model results: `../mechanisms/FINDINGS.md`.

## Shape of the network

| Part | Tensors | Shape (out × in) | Notes |
|---|---|---|---|
| Token embedding | `token_embd` | 248,320 × 1024 | **Tied**: the same matrix is the output head (no `output.weight`). |
| 18 Gated DeltaNet layers (0-2, 4-6, …, 20-22) | `attn_qkv` 6144 × 1024, `attn_gate` 2048 × 1024, `ssm_alpha`/`ssm_beta` 16 × 1024, `ssm_conv1d` (4 taps), `ssm_a`, `ssm_dt`, `ssm_norm` 128, `ssm_out` 1024 × 2048 | 16 heads × 128 for q, k and v | Linear attention with a decaying memory and a 4-tap causal convolution on q, k, v. |
| 6 full-attention layers (3, 7, 11, 15, 19, 23) | `attn_q` 4096 × 1024 (query + output gate), `attn_k`/`attn_v` 512 × 1024, `attn_output` 1024 × 2048, q/k norms | 8 query heads, 2 KV heads, head size 256 | Gated softmax attention, partial rotary embedding. |
| Dense MLP in every layer | `ffn_gate`, `ffn_up` 3584 × 1024, `ffn_down` 1024 × 3584 | SwiGLU | No experts. |
| Norms | `attn_norm` before the mixer, `post_attention_norm` before the MLP (despite its name), `output_norm` | 1024 | Pre-norm only; no norm after a sublayer. |
| MTP block (layer 24) | full attention + MLP + `nextn.eh_proj` 1024 × 2048 | | Predicts one token further; not used in normal decoding. |

Layer pattern: 6 × (3 DeltaNet → 1 full attention), each followed by a dense MLP.

## Data flow

token id → embedding row (1024) → for each layer: x += mixer(norm(x)); x += MLP(norm(x)) → final norm → the same embedding matrix as the output head → logits.

## What the weights and one small probe say about each stage

1. **Layer 0 replaces the token vector.** The CPU probe (`probe_q08_states.py`, 600 WikiText-103 validation tokens, logged in `jobs/probe_log.tsv`) shows that the residual entering layer 1 has a cosine of only 0.11 with the current token's own embedding, and 0.03 or less from layer 3 on.
   Layer 0's DeltaNet and MLP write vectors much larger than the embedding. **Solid.**
2. **Reading a neuron through the raw embedding does not predict what it does.** Even in layer 0, where the MLP input is the embedding plus one DeltaNet output, the correlation over tokens between a neuron's activation on real text and its activation on the raw embedding has median 0.03 (90th percentile 0.16). In layers 1-23 the median is about 0 and the 90th percentile 0.08-0.12. The top-20 firing neurons for a token overlap 0-2% between the two. **Solid for this model.** This is why the earlier direct-path readings of Qwen4 gave noise.
3. **DeltaNet layers hold memories on very different time scales.** With the input-dependent part of the gate set to zero, each head's decay per token ranges from about 0.01 (forgets at once) to 0.9999 (keeps thousands of tokens). Layer 0 has the widest spread (0.009 to 1.0). Layer 1 has the shortest median memory (0.55 per token, about 2 tokens). This fits the earlier finding that DeltaNet convolutions provide the one-token shift that induction heads need. **Weight fact solid; role is a hypothesis.**
4. **Full-attention layers are the copy machinery.** Five of the six attention layers contain heads whose OV circuit copies tokens (best copy z-score per layer 9.3, 9.0, 5.6, 2.7, 0.8 for L7-L23; `ov_heads.py q08 3000`, on the 3,000 most frequent shared tokens). This matches the induction heads found by running the model (L11H1, L15H7). **Solid.**
5. **Late layers write into the output space.** Writers' overlap with the top-64 unembedding directions is at chance (0.9-1.0×) through layer 14, then rises: L15 attention 1.22×, L19 attention 1.34×, L23 MLP down 1.26×, MTP MLP 1.33×. Readers' overlap with the embedding's top directions is at chance everywhere except the last attention layer and MLP (1.2-1.3×). **Solid as a weight statistic.**
6. **Stable ranks:** the full-attention value matrices are low-rank in the last layer (L23 `attn_v` stable rank 8), and DeltaNet `qkv` stable rank falls from 50-70 in the middle to 18-19 in layers 18-22. Late layers read few directions.

## Wiring

`composition.py` compares each writer's top-32 output directions with each later reader's top-32 input directions (1 = chance; table in `maps/stats_q08.md`).

- Links are local. The mean score is 2.9 within a layer, 2.1 one layer apart, 1.5 three apart, and falls to chance (1.0-1.1) about 8-10 layers apart. **Solid.**
- The strongest links run from one DeltaNet's output into the next mixer's input (L0 → L1 7.6, L9 → L10 7.7, L5 → L6 6.5) and from attention outputs into the same layer's MLP (L11 8.2, L3 6.2). The network is a chain of short hops, not a set of long-range shortcuts.
- The readers most aligned with the token embedding are the late MLPs (L23 gate/up 2.0×, L16-22 1.4-1.8×). Because the embedding is also the output head here (tied), this means late MLPs read "which token is being predicted" directions, not the input token.

## Hypothesis for the whole

Layer 0 turns each token, together with its few predecessors (through the 4-tap convolution), into a new contextual code that is unlike the embedding. The middle DeltaNet layers keep running summaries at many time scales; the six attention layers fetch exact earlier tokens (induction). Only the last third writes in directions the output head reads. A static reading has to start from layer 0's output, not from the embedding.
