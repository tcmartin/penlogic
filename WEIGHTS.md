# What we read from the weights

We opened three local Qwen checkpoints without running them: Qwen3.5-0.8B (BF16), Qwen3.8-27B (Q4_K_M GGUF) and Qwen4-35B-A3B (IQ4_XS GGUF). The scripts are in [weights-notes](weights-notes). They read file metadata and selected rows of the embedding and output matrices with NumPy. PenLogic only keeps the discrete results: a word-neighbour table and the tool-call format. No model runs when PenLogic answers.

## The tool-call format

All three chat templates use the same format. The tool list goes in a `<tools>` block as JSON. A call looks like this:

```
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

Qwen3.5 and Qwen3.8 send tool results back inside a user turn wrapped in `<tool_response>`. Qwen4 uses a separate `tool` role. PenLogic writes calls in this format ([chat.py](chat.py), `qwen_format`) and also serves the OpenAI-style `tool_calls` field, so the same clients work with it.

## Architecture facts from the metadata

| | Qwen3.5-0.8B | Qwen3.8-27B | Qwen4-35B-A3B |
|---|---|---|---|
| Layers | 25 | 65 | 41 |
| Width | 1,024 | 5,120 | 2,048 |
| Full attention | every 4th layer, the rest linear | every 4th layer, the rest linear | every 4th layer, the rest linear |
| Experts | — | — | 256, 8 used per token |
| Output matrix | shared with input embeddings | separate | separate, behind an extra down/up/norm stage |
| Vocabulary | 248,320 | 248,320 | 248,320 |

All three share one tokenizer. None has a token for any number with two or more digits, so every model reads and writes numbers one digit at a time. PenLogic parses whole numbers, which is one reason its arithmetic is exact.

## Word neighbours

For 17,123 common English words that are single tokens in all three models, we ranked each word's 40 nearest neighbours in each model's input embeddings and merged the three lists. PenLogic uses the top neighbours in three places:

- The tool caller matches request words to function and parameter names, so "forecast" counts toward `get_weather` and "purchase" toward `buy_ticket`.
- A word that resembles values seen in a parameter counts as a likely value for it, so "teal" fits `color` because "blue" and "green" filled it before.
- The chat answers "a synonym for X" with the first neighbour that is not an inflection or a negation. Happy gives pleased, big gives huge, smart gives intelligent, quick gives rapid and begin gives start.

Neighbours also include opposites and things of the same kind, so "buy" sits next to "sell" and "book" next to "movie". The tool caller gives them partial weight for that reason.

## Facts stored as directions

Some relations appear as a constant offset between word vectors: Paris − France + Japan lands near Tokyo. We averaged the offset over eight known pairs and predicted held-out pairs.

| Relation, held-out pairs correct | 0.8B embeddings | 3.8 embeddings | 3.8 output | 4 embeddings | 4 output |
|---|---:|---:|---:|---:|---:|
| Country → capital | 20/36 | 0/36 | 2/36 | 5/36 | 18/36 |
| Country → language | 21/26 | 8/26 | 21/26 | 21/26 | 21/26 |
| Singular → plural | 14/19 | 2/19 | 2/19 | 6/19 | 3/19 |
| Verb → past tense | 12/23 | 1/23 | 4/23 | 2/23 | 12/23 |
| Opposites | 0/24 | 0/24 | 0/24 | 1/24 | 0/24 |

The smallest model stores relations most plainly. Its embedding matrix also produces its output words, which may force that structure. The large models keep less of it in their input embeddings. Qwen4's output matrix keeps more. Opposites never form a consistent direction. Combining the sources did not beat the 0.8B embeddings alone.

Except for language, these are too unreliable to state as facts. So PenLogic does not use them. Most of what these models know is computed by their layers, and a program that never runs the layers cannot recover it this way.

## What did not work

We measured how much each word's input embedding, passed straight through the final norm and output matrix, favours the `<tool_call>` token in Qwen3.8. The top words were "radios", "sonic" and "harbor". The decision to call a tool is made deeper in the network, so we dropped this signal. Qwen4's output head has an extra stage, so the same calculation does not apply to it.
