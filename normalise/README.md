# normalise: varied wording to canonical wording, without a neural network

A shared component. The maths solver uses it first; the PenLogic parser and the shared
workspace can call it the same way.

```python
import sys; sys.path.insert(0, "/home/trevor/Projects/Research/penlogic-math/normalise")
from normalise import normalise
text2, confidence = normalise("Sam picked up 5 biscuits.", domain="gsm")
```

- `domain` names a model file, `normalise/models/<domain>.json`. Nothing in the code is
  specific to maths; a domain is learned from its own pairs and canonical text.
- Numbers and capitalised names are always copied unchanged.
- `confidence` is in [0, 1]: 0 means nothing was rewritten; higher means the rewrite made
  the text much more like the domain's canonical text (trigram score per word).
- `normalise(text, domain, return_rules=True)` also returns the rules it used.

## How a domain is learned

```sh
python normalise.py train DOMAIN PAIRS.jsonl CANON.txt
```

`PAIRS.jsonl` holds `{"src": varied text, "tgt": canonical text}`; `CANON.txt` holds
canonical text, one item per line.

1. IBM Model 1 word translation tables in both directions (EM).
2. Word alignments kept where both directions agree, grown to neighbouring links.
3. Phrase pairs up to three words on each side that are consistent with the alignments;
   a rule "varied phrase -> canonical phrase" is kept when seen at least twice and it is
   at least a quarter of that phrase's translations.
4. A word trigram model of the canonical text.
5. Decoding: a monotone beam over positions; at each one, copy the word or apply a rule;
   the score is the rule's log-probability plus its learned weight plus the trigram score.

## Reward

`reweight(domain, rewards)` moves rule weights by a task reward. For maths,
`reward.py` normalises the reworded training problems, lets the strict z3 formaliser
read them, and rewards the rules used when the formaliser forces the known answer
(penalises them when it forces a wrong one).

## Data for the `gsm` domain

- `data/pairs_0.jsonl`, `data/pairs_1.jsonl`: two rewordings each of 1,200 GSM8K
  dev-train problems, written by separate agents, number-checked. Never tune, dev-check
  or test problems.
- `data/gsm_pairs.jsonl`: those rewordings paired with the original text.
- `data/gsm_canon.txt`: the 5,000 dev-train problems used for training the solver.
