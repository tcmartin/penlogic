# Mixed-skill questions (questions that need two or more modules)

| Set | Written | Before composer | After |
|---|---|---|---|
| mixed_cases.py (24) | by me, before the composer | 2/24 | 24/24 (tuned on it) |
| mixed_dev2.py (40) | by a separate agent, blind to the code | **3/40** with composer frozen at 715c761 (the honest held-out score) | 39/40 after pipeline.py, which was written after reading those failures, so this is a tuned score. The miss needs a road distance between two cities (world knowledge the system lacks). |
| conv_cases.py (44) | earlier conversation test | 32/44 | 32/44 (no regressions) |

A third set, written blind, is the next honest check.
