# Mixed-skill questions (questions that need two or more modules)

| Set | Written | Before composer | After |
|---|---|---|---|
| mixed_cases.py (24) | by me, before the composer | 2/24 | 24/24 (tuned on it) |
| mixed_dev2.py (40) | by a separate agent, blind to the code | **3/40** with composer frozen at 715c761 (the honest held-out score) | 39/40 after pipeline.py, which was written after reading those failures, so this is a tuned score. The miss needs a road distance between two cities (world knowledge the system lacks). |
| conv_cases.py (44) | earlier conversation test | 32/44 | 32/44 (no regressions) |
| mixed_sealed.py (60) | by another agent, blind to the code and to both earlier sets; sha256 857be781… | **24/60** at commit 2cf3365, scored once before anyone read a failure: two skills 15/27, three skills 8/24, four skills 1/9. 24 of the 36 misses were wrong answers, 12 were refusals. | |

The sealed score is the honest one. Tuning on the first two sets lifted them to 24/24 and 39/40 but carried over only partly, and it made the parser answer confidently when it was wrong.

## The value grammar (flow.py), which replaced the composer

The sealed failures showed that pattern rewriting answers confidently when it understands only part of a question. flow.py instead requires every clause to match a known form and every noun phrase to resolve to a value, or it declines. After building it on all three sets (all are now dev data):

| Set | Score | Wrong answers |
|---|---|---|
| mixed_cases (24) | 24/24 | 0 |
| mixed_dev2 (40) | 39/40 | 0 (the miss needs a road distance between two cities) |
| mixed_sealed (60) | 60/60 | 0 |
| conversation test (44) | 32/44 | unchanged |

These are tuned numbers. A new blind set is the next honest check.

## Second sealed set (100 questions, blind), scored once at c2d52bc

**16/100**: two skills 9/47, three skills 7/36, four skills 0/17. 84 misses: 74 refusals, 10 wrong answers.

The grammar reached 60/60 on the set it was built from and 16/100 on fresh phrasing. Hand-written patterns fit what they were written against. Refusing rather than guessing kept wrong answers down, but coverage did not transfer. The next step has to make the mapping from wording to operations learned or derived rather than typed in.
