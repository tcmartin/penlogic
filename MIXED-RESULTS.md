# Mixed-skill questions (questions that need two or more modules)

| Set | Written | Before composer | After |
|---|---|---|---|
| mixed_cases.py (24) | by me, before the composer | 2/24 | 24/24 (tuned on it) |
| mixed_dev2.py (40) | by a separate agent, blind to the code | **3/40** with composer frozen at 715c761 (the honest held-out score) | 39/40 after pipeline.py, which was written after reading those failures, so this is a tuned score. The miss needs a road distance between two cities (world knowledge the system lacks). |
| conv_cases.py (44) | earlier conversation test | 32/44 | 32/44 (no regressions) |
| mixed_sealed.py (60) | by another agent, blind to the code and to both earlier sets; sha256 857be781… | **24/60** at commit 2cf3365, scored once before anyone read a failure: two skills 15/27, three skills 8/24, four skills 1/9. 24 of the 36 misses were wrong answers, 12 were refusals. | |

The sealed score is the honest one. Tuning on the first two sets lifted them to 24/24 and 39/40 but carried over only partly, and it made the parser answer confidently when it was wrong.
