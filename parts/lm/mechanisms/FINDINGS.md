# What Qwen3.5-0.8B relies on for next-token prediction (WikiText-103 validation)

Date: 2026-12-30. All numbers come from the scripts in this folder; full tables are in `TABLES.md`.
Only the validation split was used. The test split was not read.

## Setup

- Model: Qwen3.5-0.8B base, BF16, from the local Hugging Face cache. It has 24 layers (not 25).
  Layers 3, 7, 11, 15, 19 and 23 use full softmax attention (8 query heads, 2 KV heads, head size 256).
  The other 18 layers are Gated DeltaNet layers (16 heads, a 4-tap causal convolution on q/k/v, a decay gate and a write strength).
- Text: 64 evenly spaced, non-overlapping windows of 1024 tokens from `tok/validation.u32` (65,472 targets).
  The context-length test uses 1280-token windows ending at the same places.
- N-gram counts come from `tok/train.u32` (123.6M tokens), counted only for contexts that occur in the 64 windows.
- Ablation means "mean ablation": replace a head's or a layer's output with its average over 16 windows of natural text.
- GPU runs were each under 5 minutes. The other process on the GPU was not touched.

## Findings

### 1. Baseline

The model scores 3.012 nats per token (perplexity 20.3) and 43.0% top-1 accuracy.
Loss falls with position in the window: 7.06 at position 1, 3.95 at positions 16-31, 3.10 at 128-255, 2.84 at 512-1023.

### 2. Copying from earlier in the text is a large, separate mechanism

- 25% of targets come right after a two-token sequence (bigram) that already appeared in the window.
  For 8.8% of all targets, the token that followed the earlier copy is the right answer.
  On those, the model's loss is 0.31 and its accuracy 93%. On the other 16.3%, where copying would be wrong, the loss is 3.59.
- The model does not copy blindly. At bigram-repeat positions its top guess equals the copy guess 46% of the time; the copy guess is right 35% of the time.
- Copying is done by induction heads in the attention layers. On a random 128-token sequence repeated twice:
  - L15H7 (score 0.99) and L11H1 (0.97) put almost all their attention on the token after the earlier occurrence.
    Next are L19H6 (0.86), L19H7 (0.78), L23H3 (0.70), L15H5 (0.68) and L19H5 (0.66).
  - On natural text, L11H1 and L15H7 put about 0.4 of their attention on the token that followed an earlier copy of the current token.
  - The second copy of the random sequence costs 0.05 nats per token in the clean model.
    Ablating the top 2 induction heads raises that to 2.47, the top 8 to 5.93, and the top 16 to 12.2, which equals the first, unseen copy (12.4).
  - On natural text the effect is smaller, because the model has other routes:
    | heads ablated | overall loss | bigram-repeat loss | non-repeat loss | loss where copy is right |
    |---|---|---|---|---|
    | none | 3.012 | 2.441 | 3.204 | 0.305 |
    | top 2 | 3.050 | 2.520 | 3.227 | 0.523 |
    | top 8 | 3.188 | 2.750 | 3.335 | 0.989 |
    | top 16 | 3.688 | 3.590 | 3.721 | 2.554 |
  - Ablating any single head changes the natural-text loss by at most 0.15 nats (L7H2, which is not an induction head). The top induction heads cost 0.01-0.05 each.
- None of the attention heads is a previous-token head (attention to position i-1 is at most 0.11 for every head).
  The one-step shift that induction needs comes from the DeltaNet convolutions (finding 6).
  Ablating DeltaNet layer 14, just before the L15 induction heads, raises the random second-copy loss from 0.05 to 1.01.
- The DeltaNet layers cannot copy random tokens on their own: with all 6 attention layers ablated, the second copy costs 13.1 nats.

Code component: a copy model that finds the longest suffix of the current context that appeared earlier in the document and predicts what followed it.
Its reliability rises with match length (share of targets where its top guess is right):

| longest earlier match | share of targets | copy top guess right | model loss | 5-gram loss |
|---|---|---|---|---|
| none | 38.6% | - | 3.15 | 4.07 |
| 1 token | 36.2% | 11.7% | 3.24 | 4.65 |
| 2 tokens | 14.0% | 27.4% | 2.75 | 4.24 |
| 3 tokens | 5.5% | 37.2% | 2.35 | 3.63 |
| 4-5 tokens | 3.9% | 39.9% | 1.96 | 3.47 |
| 6-8 tokens | 1.7% | 61.3% | 1.34 | 2.85 |

Mixing weights for the copy distribution, fitted on even windows: 0.1, 0.2, 0.2, 0.2, 0.3, 0.3, 0.4, 0.6 for match lengths 1 to 8, plus 0.05 for a whole-window unigram cache.
The model needs fewer matched tokens than this rule: it reaches 93% accuracy whenever the copy is right after only a two-token match, so it also judges whether the copy fits.

### 3. Distant context matters, mostly through copying

Same 2,048 targets, context cut to exactly c tokens:

| context tokens | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|---|---|---|
| model loss | 7.28 | 6.28 | 5.60 | 4.88 | 4.19 | 3.65 | 3.32 | 3.00 | 2.77 |
| model top-1 | 0.11 | 0.15 | 0.19 | 0.24 | 0.29 | 0.34 | 0.39 | 0.44 | 0.47 |

- With short contexts the model is worse than an n-gram model on the same targets (bigram 4.88, trigram 4.35, 5-gram 4.12).
  It only matches the 5-gram at about 16 tokens of context. Adding an `<|endoftext|>` token in front makes short contexts worse, not better (8.62 at c=1).
- Going from 256 to 1024 tokens of context saves 0.23 nats per token. 76% of that saving is on targets whose token appears in the far part (256-1024 tokens back) but not nearby:
  - 4.7% of targets have their exact trigram only in the far part. Their loss drops from 2.59 to 0.72 (38% of the saving).
  - 10.1% of targets have the token itself (not the trigram) only in the far part. Their loss drops from 4.10 to 3.25 (38% of the saving).
  - 28.9% of targets never appear in the 1024-token context. Their loss barely moves (5.30 to 5.24, 7% of the saving).

Code component: the copy model and a unigram cache should search the whole document (at least 1024 tokens), not a short window.
A token-level cache matters as much as exact-sequence copying for long-range gains.

### 4. The model is not mainly a trigram lookup

Targets at position 4 or later; n-gram settings fitted on even windows, numbers reported on odd windows. The n-gram model uses interpolated absolute discounting, which is simpler than modified Kneser-Ney.

- Loss: model 3.08; 5-gram 4.24; 4-gram 4.31; trigram 4.45; bigram 4.94; unigram 7.14.
- Top-1 accuracy: model 41.8%; 5-gram backoff argmax 33.3%; trigram 28.5%.
- The model's top guess matches the trigram's top guess on only 38% of targets.
  Where they disagree (62% of targets), the model is right 33% of the time and the trigram 10%.
  Where they agree, both are right 60% of the time.
- The model beats the trigram in every context-frequency bucket, including two-token contexts seen over 10,000 times in training (2.95 vs 4.48).
  So it is not a two-token lookup table that only uses statistics when it has them.
- The exception: when one continuation takes over 80% of a frequent trigram context (7.1% of targets), the trigram wins (0.45 vs 0.88 loss; 94% vs 84% accuracy).
  The target tokens where the model loses most against the 5-gram are mostly WikiText formatting: ` @` (as in ` @-@ `) alone accounts for 8.4% of that excess, then ` ,`, ` =`, ` the`, a bare space, ` '` and ` \n`.
  The model was not trained on this formatting; the n-gram was counted from the same corpus.
- Mixing the LLM with the code model (20% weight on code) gives 2.856, 0.22 nats better than the LLM alone. In-domain counts add real information on this corpus.

Code component: an in-domain n-gram (5-gram or longer) remains the backbone for fixed formatting and frequent phrases, where it beats the LLM.
It does not explain the rest: a 5-gram + copy + unigram-cache mixture scores 3.98, closing only 0.26 of the 1.16-nat gap to the model.
73% of the remaining gap is at positions with no earlier bigram match, so most of what is missing is generalization beyond exact matches, not more copying.

### 5. Where in the network the work happens (whole-layer mean ablation, 32 windows)

- DeltaNet layer 0's mixer is essential: ablating it raises loss from 2.96 to 10.14. Every later layer depends on the local mixing it does.
- Every other single mixer costs 0.25 nats or less (layer 1: +0.25, layer 6: +0.18, layer 23 attention: +0.19).
  Ablating attention layer 3 slightly helps on this text (-0.03).
- MLPs: each costs 0.02-0.23 nats, except the last one (layer 23), which costs +0.93.
- All 6 attention layers together cost +0.95 (3.91), with bigram-repeat positions hit harder (4.03) than others (3.87).
- Attention heads in layers 3 and 7 spread their attention over long distances. A few heads attend mostly to the current token (L7H0, L7H7, L23H2, L23H6) or to earlier copies of the current token (L3H7: 0.50).

The model spreads its computation widely and has redundant routes. Apart from layer 0's local mixing, the final MLP and the induction-head group, no single part carries a large share.

### 6. DeltaNet convolutions and memory lengths

- The 4-tap convolutions put most query weight on the current token (45-81% of |weight|).
  In layers 0-14 they put most key weight on the previous token (46-73%).
  This query-current/key-previous offset is the shape of a "what followed this token before" memory. That reading is not tested here, and the random-sequence result in finding 2 shows these layers do not copy unseen tokens without the attention layers.
  Value taps lean to the previous token in layers 1-14 and to the current token in layers 16-22.
  These shares are a rough proxy: they ignore input scale.
- Decay-gate half-lives (median per head on natural text) range widely. Of the 288 DeltaNet heads, 40 are under 2 tokens, 66 are 2-20, 51 are 20-200, 43 are 200-2000, and 88 are over 2000 (almost no decay).
  The average write strength (beta) is 0.2-0.56. The delta rule also overwrites memories with similar keys, so real memory is shorter than these half-lives.

Code component: in-document statistics kept at several time scales, roughly 2, 20, 200 tokens and the whole document, rather than one cache size.

## What this suggests for the code-only model, in order of measured size

1. Use the whole document as context. 256 -> 1024 tokens is worth 0.23 nats for the LLM, and 76% of that is from tokens or trigrams seen far back.
2. Longest-match copy plus a document unigram cache, with weights rising with match length (0.1 at 1 token to 0.6 at 8). On its own this moves a 5-gram from 4.24 to 3.98.
3. A strong in-domain n-gram for formatting and fixed phrases, where it beats the LLM (7% of targets).
4. The largest remaining gap (about 0.9 nats per token at non-repeat positions) needs something that generalizes across similar contexts, not exact counts.
   In the LLM this comes from layer 0's local mixing feeding many redundant layers and the final MLP.

## Limits

- WikiText's formatting differs from the model's training text, which makes the n-gram look relatively better than it would on ordinary prose.
- The n-gram model is interpolated absolute discounting. Modified Kneser-Ney would probably be 0.1-0.2 nats better; this was not measured.
- Single-head and whole-layer ablations use 32 windows; top-k head ablations and the baseline use 64. Compare deltas only against the matching clean run (2.959 for 32 windows, 3.012 for 64).
- Mean ablation removes a component's input-specific signal but keeps its average. Zero ablation was not run.
- The 4-gram-context (5-gram) counts use a 64-bit hash of the 4-token context. Collisions are very unlikely but possible.

## Files

- `common.py`: model loading, window selection, chunked log-prob computation, repeat masks.
- `run_baseline.py` -> `baseline.json`, `baseline.npz`: finding 1, repeat splits.
- `run_heads.py heads` -> `heads.json`: induction and previous-token scores, single-head and top-k ablations.
- `run_heads.py layers` -> `layers.json`: whole-mixer and MLP ablations.
- `run_attn_profile.py` -> `attn_profile.json`: attention distance profiles, natural-text induction and duplicate scores, `<|endoftext|>`-prefixed context curve.
- `run_context.py` -> `context_curve.json/.npz`; `analyze_context_gain.py` -> `context_gain.json`.
- `ngram_stats.py` -> `ngram_targets.npz` (train-split counts per target); `analyze_ngram.py` -> `ngram_analysis.json`, `cache_targets.npz`.
- `run_deltanet.py` -> `deltanet.json`.
- `make_tables.py` -> `TABLES.md`. Logs: `*.log`.
