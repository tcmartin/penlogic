# How PenLogic learns from examples, reading and experiments

The new learner can fit a named classification task during a conversation, build a sequence model from paired text, or learn the behavior of a resettable simulator through actions. Each task has its own examples or immutable model. These are distinct learning algorithms. We have no evidence that PenLogic has extracted Glimmer's general learning algorithm or reached frontier performance.

## Try the installed build

```bash
cd ~/Projects/Research/penlogic/workspace
python3 -BS chat.py --compact --history lessons.jsonl
```

The portable subset also runs with Python's site packages disabled.

```bash
cd ~/Projects/Research/penlogic/portable-v4
python3 -BS src/mini.py --history lessons.jsonl
```

The local v4 installation takes 24,177,640 bytes (23.06 MiB) before your journal. That includes the pronunciation and morphology tables, the optional one-bit Glimmer projections and five simulated environments. Python and system libraries are separate. [The portable test](check_portable.py) copies the directory, limits Python file opens and blocks network connections. It exercises the main skills across process restarts. The source GGUF and full word tables stay outside the copy.

Try these lines in either interpreter.

```text
/study sensor [[[1,2],"low"],[[2,1],"low"],[[9,8],"high"],[[8,9],"high"]]
/predict sensor [7,8]
/request sensor {"query":[7,8],"pool":[[3,2],[8,8]]}
/study sensor [[[8,8],"high"]]
/say computer
/sequence lemma swimming
/plan depot delivered after east north
```

You can replace the numeric vectors with text. Use a single input type and vector length per name. Give at least two distinct examples for each of two to twelve labels. A task holds up to 48 examples. Use another name to keep an alternative interpretation. The journal is plaintext. Only the terminal interpreters write it. Chat API clients supply previous user messages. A prediction does not become training data unless you explicitly teach it.

## What transferred from Glimmer?

I sampled 12 aligned coordinates in each of 1,664 query heads and their grouped keys across 52 blocks. I ranked heads by signed, norm-weighted alignment. For the top six I then measured all 128 coordinates on centered input embeddings in groups of 32. The top ensemble matched identical embeddings 1,024 times out of 1,024. The middle six matched 166 times. Rotating key positions without moving the answer index gave zero hits for the top ensemble.

This tests raw Q/K geometry. It omits contextual layer activations, positions, attention gates and the rest of the forward pass. Exact symbolic lookup can also solve this identity task.

The harder test used earlier WordNet five-way episodes with two examples per class and new query words. A linear combination fitted on 250 training episodes scored the following on 400 episodes drawn from other noun groups. Words recur across episodes.

| Similarity features | Correct out of 6,000 |
|---|---:|
| Compact word cosine, averaged per class | 4,218 |
| Six heads alone | 2,929 |
| Compact cosine with full projected features | 4,254 |
| Compact cosine with one-bit projections | 4,240 |

The [portable scoring code](binding.py) reproduced the one-bit count. The 3,020,384-byte table stores signs of raw projections with a separate fitted coefficient file. Set PENLOGIC_SELECTOR=binding to use it on single vocabulary words. The gain is small and earlier PenLogic methods also reach this range. [Scan](results/learning/binding.log), [full transfer](results/learning/transfer.log), [packing](results/learning/bake.log) and [runtime](results/learning/binding-live.log).

## Training the selector

For each lesson PenLogic builds candidate comparisons, including local text patterns, positions, order relations, per-axis distances, rescaled vectors and available semantic similarities. Each representation votes on examples it did not receive as labels for that vote. Feature scales use all support inputs. The learner measures separation, consistency and query margins. The fixed rule gives more weight to comparisons with better leave-one-out results.

I trained a linear scoring rule by mutating its coefficients and retaining improvements. I also trained an eight-unit neural scorer on CPU. They saw 1,400 synthetic lessons. On 400 more synthetic lessons the linear rule scored 376 and the neural rule 377, against 368 for the fixed rule. The neural scorer is optional.

| Three-way lessons, 180 per row | Equal votes | Fixed | Linear | Neural |
|---|---:|---:|---:|---:|
| Iris | 147 | 163 | 161 | 161 |
| Wine | 151 | 161 | 159 | 159 |
| Digits | 164 | 162 | 160 | 160 |
| Final pronunciation token | 138 | 165 | 164 | 163 |
| Noun groups | 121 | 139 | 146 | 147 |
| Total | 721 | 790 | 790 | 790 |

Each lesson has two to four examples per class and one new query. Examples may recur across lessons. The selectors did not train on those data in this comparison. Existing lexical weights and the historical noun probes use WordNet. These are development experiments. No MMLU or ARC data entered the runs.

A second search fitted a selector on four domains and scored the fifth, rotating the excluded domain. It scored 787/900. The shipped experimental cross selector then refitted all five domains. Use PENLOGIC_SELECTOR=fixed (default), equal, linear, neural, cross or binding. [Synthetic validation](results/learning/meta.log), [real data](results/learning/selector-eval.log), [cross-domain search](results/learning/cross.log).

On 450 more lessons the learner could request one label from six candidates. The baseline scored 384 without help. Uniform selection gave 386.5 expected hits, calculated by scoring every choice. Choosing the nearest under the lesson's weighted comparisons gave 399. A policy trained on the other four domains got 394. The best possible choice among the six would give 422. The default uses proximity. PENLOGIC_ACQUISITION=learned enables the refitted policy. [Acquisition log](results/learning/acquire.log).

A separate restart check used 100 names with conflicting label conventions. All 300 initially correct predictions were unchanged after journal replay. Isolation protects earlier names. It does not guarantee that extending the same task will preserve unseen predictions. [Retention log](results/learning/retention.log).

## Reading paired text

The C++ learner infers an alignment between each input character and zero, one or two output tokens. It iteratively revises chunk costs and creates features for observed neighborhoods up to six characters long. On a mistake it raises votes for the demonstrated chunk and lowers them for its prediction. The exported table contains averaged, quantized votes. The default decoder uses no neural model.

* CMUdict 0.7a supplied 98,165 training spellings. The learner skipped 16 outside its alignment limits. It learned from the first pronunciation and stored 720,276 contexts in 16,516,837 bytes. The fit took 94 seconds wall time, 11.79 user CPU seconds and 318,336 KiB peak memory. All variants of each spelling stayed together. On 5,737 development spellings, context alone gave 3,249 exact matches and a single-primary-stress decoding preference gave 3,562. That preference slightly worsened phone error on development but improved whole-word accuracy, so I selected it before testing.
* On 11,604 held-out spellings the chosen decoder got 7,282 whole pronunciations right (62.8%) and 7,871 ignoring stress (67.8%). Exact matching accepts any listed variant. Ignoring stress, there were 5,596 edits for 73,114 phones in the first listed variants (7.65%). [Fit](results/learning/fit.log), [development](results/learning/dev.log), [stress](results/learning/dev-stress.log), [test](results/learning/test.log).
* The same trainer then learned to map WordNet exception forms to base forms. We grouped by base form, trained on 4,417 usable rows and skipped one. The new 528,682-byte table scored 895/1,041, compared with 53 for stripping a short fixed list of common suffixes. The earlier pronunciation file stayed byte-identical. The exception list is a narrow task. Predictions can still be wrong on familiar words such as geese. [Morphology log](results/learning/morphology.log).

To learn another sequence task, use a new name and a text file with one ASCII input string followed by whitespace-separated output tokens per line. Input length is limited to 64 bytes. The vocabulary can have 255 output tokens. The trainer needs a C++17 compiler.

```bash
python3 -BS learn_local.py newskill pairs.txt --epochs 6
```

Then use `/sequence newskill input`. The installer refuses an existing name and links the completed file into the skill directory only after opening it successfully. Plain unstructured articles do not provide this supervision.

## Learning through experiments

The agent sends action sequences to a deterministic simulator that resets before every query. It merges histories that predict the same future observations, then splits them when a counterexample distinguishes them. It uses breadth-first search over the learned states to reach a requested observation. The trainer sees actions and observations. The scorer alone inspects the true state graph to check equivalence over all reachable pairs of states.

On four development warehouses random challenges missed one distinction even though all delivery trials passed. Adding directed probes for predicted outcomes corrected it. On 32 fresh 5×5 warehouses the agent made 124,925 reset queries and took 2,442,486 actions. It recovered equivalent behavior on every map and produced 512 shortest delivery plans on 512 sampled histories. Reusing the reset plan succeeded 162 times. The simulator ran this experiment in 17 seconds locally. These are small simulated problems with exact resets and no perception noise. [Initial](results/learning/machines.log), [directed](results/learning/directed.log), [fresh](results/learning/new-worlds.log).

Selecting a shorter schedule on eight training worlds cut training cost but failed transfer. It recovered only 25 of 36 additional machines, including 3 of 12 dispatch systems. I kept the longer schedule. A separate adaptive version records distinctions only where needed and caches trace prefixes. Both versions recovered all 36 machines in a fresh comparison. Adaptive exploration used 647,602 warehouse actions against 885,069, 97,539 against 98,574 on random machines, and 165,846 against 168,892 on dispatch systems. [Schedule search](results/learning/explore.log), [adaptive comparison](results/learning/sparse.log).

To teach a trusted local simulator, call `learn_local.practice(name, actions, observe)` from Python. The callback receives a tuple of action names and must return one string per action starting from reset. It runs locally. Only connect a simulator where repeated exploration is appropriate. The learner checks observed predictions and has finite budgets. It cannot certify unseen behavior without an independent reference model.

## Reproduction

Use the existing local Glimmer, word tables and CMUdict files. Run from a checkout with the project Python environment, NumPy, gguf and scikit-learn's bundled CSV files. Use a fresh output path. Compiled models and source corpora remain local.

```bash
export OPENBLAS_NUM_THREADS=1
export PENLOGIC_SKILLS=../learning-new
D=$PENLOGIC_SKILLS
DATA=$(python -c 'import sklearn,pathlib;print(pathlib.Path(sklearn.__file__).parent/"datasets/data")')
python inspect_binding.py ../fold-v1/shelf.json "$D"
python binding_transfer.py "$D" ../fold-v1/shelf.json ../wordnet.zip ../fold-v1/mixed256.bin
python bake_binding.py "$D" ../fold-v1/shelf.json ../wordnet.zip ../fold-v1/mixed256.bin
python3 -BS lesson_data.py ~/nltk_data/corpora/cmudict/cmudict "$D/reading"
python3 -BS learn_local.py speech "$D/reading/read.txt"
python3 -BS score_sequence.py "$D" dev
python3 -BS score_sequence.py "$D" dev --stress
python3 -BS score_sequence.py "$D" test --stress
python3 -BS morphology.py ../wordnet.zip
python train_selector.py "$D/selectors.json"
python selector_eval.py "$DATA" "$D" ../wordnet.zip
python cross_selector.py "$DATA" "$D" ../wordnet.zip
python train_acquisition.py "$DATA" "$D" ../wordnet.zip 90
python3 -BS workshop_eval.py "$D/machines" 1 4
python3 -BS workshop_eval.py "$D/new-worlds" 58912 32
python3 -BS train_explorer.py "$D"
python3 -BS sparse_eval.py
python3 -BS retention.py
python3 -BS pack_portable.py ../fold-v2/chat.plc ../portable-new "$D"
python3 -BS check_portable.py ../portable-new
python audit_binding.py ../portable-new ../wordnet.zip
```

The packer includes the checked-in selector coefficients. The three fitting scripts emit new comparison files separately. The example depot is an extra local model learned with the adaptive learner on warehouse seed 11339. The reproduction commands create warehouse1 through warehouse4.
