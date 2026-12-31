# mechanisms-deep: reading Qwen4-35B-A3B and Muse Glimmer 1.5 from their weights

Start with the maps, then the findings:

1. `MAP-qwen4-35b-a3b.md`, `MAP-muse-glimmer-1.5-30b.md`, `MAP-qwen3.5-0.8b.md`: what each network is made of, how data flows through it, per-layer statistics and a hypothesis for each stage. The generated per-layer tables are in `maps/stats_*.md`.
2. `FINDINGS-DEEP.md`: conclusions, evidence, limits, measured effect of the tables, and next steps.

## Scripts (all CPU, weights only, unless noted)

| Script | What it does |
|---|---|
| `common.py`, `fastdeq.py` | Model paths, vocabularies, the shared 12,000-token subset, and per-tensor dequantization through ggml's own C routines (LM Studio's `libggml-base.so`; checked equal to `gguf.dequantize`). |
| `build_index.py` | Parses each GGUF header once and caches tensor offsets. |
| `map_stats.py MODEL`, `render_map.py MODEL` | Per-layer statistics for the maps. |
| `composition.py MODEL` | Wiring diagram: which writers line up with which later readers. |
| `probe_q08_states.py` | The one model run: Qwen3.5-0.8B on the CPU, 600 tokens, logged in `../jobs/probe_log.tsv`. Measures how far real layer inputs are from raw embeddings. |
| `engram_probe.py`, `engram_idcheck.py`, `engram_rare.py` | Decode and check the hash of Qwen4's n-gram memory. |
| `engram_readout.py` | Direct next-token vote of the memory (none) and the neighbour structure of its vectors. |
| `engram_smooth.py`, `smooth_compare.py` | Nearest-context smoothing with memory vectors or token tables from each model. |
| `ov_heads.py MODEL`, `ov_select.py` | Attention OV circuits, copy and relation scores, summed band tables, late token-reading layers. |
| `mlp_neurons.py MODEL LAYERS` | MLP neurons as key → value memories. |
| `make_tables.py KIND` | Writes the discrete tables in `tables/`. |
| `ngram_tok.py`, `lm_tables.py`, `lm_buckets.py` | The language-model test: Kneser-Ney trigram baseline plus online components, with and without each table, on the last 20% of `data/fresh/wiki-2026-12.txt`. |
| `queue*.sh` | The job queues that ran everything one heavy process at a time. |

## Table format

Every `tables/*.npz` token table has three arrays: `src` and `dst` (int32 Qwen3.5/Qwen4 token ids) and
`w` (float16 weight of `dst` given `src`; each source's weights sum to at most 1). A `.sample.txt` next to
each shows rows for common words. The anchor files (`engram_anchor_*.npz`, `embed_anchor_vectors.npz`)
hold 50,000 frequent bigram contexts, their int8 128-d vectors and their top-32 next tokens.
