# Learning and reusing procedures offline

The portable v3 directory takes 4,063,423 bytes (3.88 MiB) before user lessons. It includes the small Glimmer-derived word table, a directed graph, definitions, the Python procedure learner, and the compiled simulator planner. The Python runtime and system libraries are separate. The original Glimmer checkpoint and wide PenLogic tables are unnecessary at runtime. We have no measurement of overall behavioral agreement with Glimmer.

## Try it

In a checkout with the local bundle installed, start full chat with the compact ranking and label models.

```bash
cd ~/Projects/Research/penlogic/workspace
python3 -BS chat.py --compact --history lessons.jsonl
```

For just the portable subset, run the following in its own directory.

```bash
cd ~/Projects/Research/penlogic/portable-v3
python3 -BS src/mini.py --history lessons.jsonl
```

The two relative file names above refer to separate histories. Use the same absolute path to share lessons. The optional journal contains plaintext teaching events. Keep it private. Without the flag, lessons last for the conversation. The server uses only history supplied by the client and does not share a journal across clients.

Try these lines one at a time.

```text
Teach cost: 1 -> 1; 2 -> 4
Apply cost: 7
/probe cost
Teach cost: -1 -> 1
Apply cost: 7
Teach delivery: ship 2 boxes 3 miles -> $17; ship 3 boxes 5 miles -> $25; ship 2 boxes 8 miles -> $32; ship 6 boxes 4 miles -> $28
Ship 5 boxes 20 miles?
What does bank mean in loans savings money?
/skills
```

The first two points fit both 3x − 2 and x². The initial answer for 7 is 19. The probe asks about −1. Giving 1 as the answer changes the prediction for 7 to 49. The delivery rule gives $74. Changes in units or word order require new examples.

Explicit pipelines use `Apply first | second: input`. A learned label can also select a procedure. For example, teach two procedures named Q and L, give a lesson with those labels, then try `Apply ?green: input`. A follow-up like `What about 9?` reuses the last explicit application.

## How learning works

* PenLogic searches integer formulas, short text transformations and constant prefixes or suffixes. For an unchanged sentence with one to three changing integers, it tests small exact linear systems over the quantities and pairwise operations. It can learn rational coefficients.
* When these fail, PenLogic tries pairs of earlier procedures. A chain can contain up to six steps. It keeps the steps as they were when learned. Later edits to a source procedure leave that chain intact. Search uses at most the first 24 and most recent 24 available skills.
* Each named procedure accepts up to 48 distinct inputs. A new candidate must replay the accepted demonstrations. A conflicting example leaves the previous version in place. Predictions on unseen inputs can change, including for the worse. Journal recovery reconstructs the rules by replaying the teaching turns under the installed code.
* For integer tasks, `/probe` looks for a small integer on which consistent formulas and compositions disagree. It asks the user to supply an answer. It can miss ambiguities outside that search. No generated text is executed as code.

## What the tests show

The following are generated development experiments with known operations. The test harness supplies exact answers to feedback questions. It excludes those inputs and all demonstrations from scoring. These tasks are narrower than general reasoning or coding.

| Feedback on 420 arithmetic tasks across ten seeds | Extra answers | Correct on 3,360 fresh inputs |
|---|---:|---:|
| None | 0 | 2,965 (88.2%) |
| Random input on the same tasks | 179 | 3,105 (92.4%) |
| Input chosen by disagreement | 179 | 3,326 (99.0%) |

Each seed varies parameters in the same seven operation families and tests 42 ordered compositions. Each task gets six demonstrations and eight queries. The original pilot used a separate set of parameters. The numbers above exclude the pilot. [Replication log](results/continual/active-replicate.log)

In a separate growing library of 56 tasks, giving the learner reusable components increased correct answers from 165 to 258 out of 280. Wrong answers rose from 20 to 22 as refusals fell from 95 to zero. This exposes the risk of generalizing from ambiguous examples. [Transfer log](results/continual/mixed-transfer-final.log)

The portable restart test learned 48 numeric tasks, added 32 text tasks, rejected 48 conflicts and retained 144 of 144 earlier predictions. New text inputs scored 32 of 32. This is a bounded retention check. The journal used 3,358 bytes before the label lesson. A separate 25-process test took 380 ms median from process startup through restoring four label examples, answering one query and exiting. [Retention](results/continual/continual-portable.log) and [restart timing](results/continual/restart-v3.log)

## What came from Glimmer

Starting with the [previous 52-block extraction](FOLD.md), we used compact cosine similarity to shortlist 96 neighbors for each of 15,731 words. We ranked them with the frozen seven-view PenLogic metric derived from Glimmer. We stored the first 24 IDs in rank order. The graph takes 755,128 bytes. The exhaustive CPU pass took 89 seconds for the first 1,024 words. We stopped it there and stopped a slow NumPy shortlist attempt. The C++ pass finished all words in 81 seconds. Top-one recall was 95.6% on that first block, which is ordered by vocabulary ID.

We fitted five coefficients by perturbing the weights and accepting improvements on 1,428 noun questions. The runtime uses cosine, forward and reverse ranks, and two measures of shared neighbors. On 3,994 reused WordNet development questions the original compact table scored 2,058, the deployed graph scored 2,122 and the larger PenLogic model scored 2,335. The graph and larger model chose the same answer 2,742 times (68.7%). These tests compare PenLogic representations. They do not test Glimmer generation. [Audit](results/continual/audit-compact.log)

The dictionary holds 42,888 WordNet definitions for 11,306 terms. A separate heuristic search fitted five coefficients on usage examples for 600 words. On 400 other words, context ranking picked the intended meaning 473 times in 1,484 examples. Word overlap got 319 and picking the first listed meaning got 250. Accuracy remains low, especially for words with many meanings. The dictionary ships with its license. Category scoring uses no definitions. MMLU and ARC stayed out of these experiments. [Context results](results/continual/sense-build.log)

## Rebuild and check

From the checkout, start with the existing wide files and fold-v1 outputs described in FOLD.md. Use fresh destinations. The offline scripts use NumPy and the local WordNet archive. Weight files and compiled binaries stay local.

```bash
export OPENBLAS_NUM_THREADS=1
mkdir ../fold-new
cp ../fold-v1/chat.plc ../fold-new/
g++ -O3 -march=native -shared -fPIC rerank.cpp -o ../edge-build.so
python fast_edges.py ../edges-new ../fold-v1/mixed256.bin ../edge-build.so
python edge_pack.py ../edges-new ../fold-new/chat.neighbors 24
../blind/env/bin/python learn_neighbors.py ../edges-new ../fold-v1/mixed256.bin ../wordnet.zip ../fold-new/chat.metric 24
python build_senses.py ../fold-new/chat.plc ../wordnet.zip ../fold-new/chat.senses
python3 -BS pack_portable.py ../fold-new/chat.plc ../portable-new
python3 -BS check_portable.py ../portable-new
python3 -BS continual_probe.py ../portable-new
python3 -BS restart_bench.py ../portable-new
python3 -BS active_probe.py --replicate
python3 -BS mixed_transfer_probe.py
../blind/env/bin/python audit_compact.py ../portable-new ../wordnet.zip
PENLOGIC_FOLD=../fold-new/chat.plc PENLOGIC_WEIGHTS=/dev/null python3 -BS -m unittest test_continual test_fold test_space test_category_transfer
```

The full chat shortcut `--compact` looks in ../fold-v2. To select another table, set PENLOGIC_FOLD to its path and omit the shortcut. Full chat still uses separate modules and data for other tasks. The portable subset handles lessons, word relations, definitions, explicit choices and simulated pushing. It has no general text generator or physical robot interface.
