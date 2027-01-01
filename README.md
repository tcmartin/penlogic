# nnstruct: sentence structure without a neural network

This library reads English and returns who did what to whom, how many, when and where,
independently of the wording. It uses the classic pre-neural recipe: an averaged-perceptron
tagger and a transition-based dependency parser trained on Universal Dependencies treebanks,
then rules over VerbNet and WordNet for semantic roles. The hot loops are C; the rest is
Python. No neural network runs at any point.

```python
from nnstruct import frames, signature
signature(frames("Jo gave Kim 3 apples.", main_only=True))
signature(frames("Kim received three apples from Jo.", main_only=True))
signature(frames("3 apples were handed to Kim by Jo.", main_only=True))
# all three: ('transfer', (('agent','jo'), ('recipient','kim'), ('theme','apple')), (('apple', 3.0),), False)
```

How to call it from other modules: [INTEGRATION.md](INTEGRATION.md). The design and what we
learned building it: [MAP-structure.md](MAP-structure.md).

RESULTS_PLACEHOLDER
