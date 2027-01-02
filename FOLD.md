# What fits in 2.16 MiB?

The local portable directory contains a vocabulary of 15,731 terms, packed word vectors, generality scores, Python code for lessons and rules, and a compiled simulator planner. It takes 2,264,659 bytes on this build, excluding Python and system libraries. It works without Glimmer installed. It cannot reconstruct Glimmer, generate arbitrary prose or replace the full PenLogic workspace.

## Try it locally

```bash
cd ~/Projects/Research/penlogic/portable-v1
python3 -BS src/mini.py --history lessons.jsonl
```

Enter one line at a time.

```text
Learn labels: red -> Q; blue -> Q; piano -> L; trumpet -> L
Classify: green
/pushsim {"cue":"green","state":[-0.5,0.4,0.3,0,1],"goals":{"Q":[0,0,0.785],"L":[0.4,0.1,0]}}
```

The lesson assigns green to Q. The simulator returns a two-axis action for ten steps. Supply updated state, next_plan as plan and next_seed as seed on the next request. State gives pusher x and y, block x and y, and angle in radians. Each goal gives block x and y and angle. No hardware interface exists.

The optional history file stores lesson and rule lines in plaintext. Reloading replays those lines. It excludes simulation state and other chat turns. Leave out --history for an in-memory session. Across 25 fresh Python processes, startup through restoring four examples, answering one query and exiting took 354 ms median and 496 ms p95. File caches were left alone.

In the full checkout, run `PENLOGIC_FOLD=../fold-v1/chat.plc python3 -S chat.py` to use the small table. The default keeps the larger model. In compact mode the multiple-choice fallback uses cosine similarity. Other chat features still need their own files.

## How much transferred?

I sampled four rows per head from both key and value matrices in all 52 Glimmer 1.5 blocks. This gave 832 directions. I projected a mixture of input and output word vectors onto those directions and onto 512 random word landmarks. I kept 256 principal components, partially whitened them and packed each coordinate into four bits. The runtime reads 128 bytes per word plus the vocabulary and existing noun generality scores. It never executes a transformer layer.

These are development comparisons on reused WordNet tasks. The last column counts answers across 400 five-way episodes with two examples per class. Words repeat. The table reports counts, and the same tasks informed the choice of size.

| Representation | Nouns /427 | Hard nouns /427 | Verbs /1570 | Hard verbs /1570 | Labels /6000 |
|---|---:|---:|---:|---:|---:|
| Scrambled axes |258|224|767|589|3738|
| Actual layer axes |265|224|807|626|3771|
| 384 landmark components |292|235|868|652|4257|
| 128 mixed components |286|215|814|619|4253|
| 256 mixed components |294|235|873|656|4241|
| Earlier combined model |318|263|989|765|4535|

The layer advantage over scrambled axes was small and uneven. Landmarks alone scored slightly higher on labels than the chosen mix. The 256-component version trades some label accuracy for stronger relations than 128 components. See [earlier comparisons](RELATION-TRANSFER.md). MMLU and ARC were untouched.

On 64 random word groups, median five-way ranking took 0.304 ms on the first pass and 0.043 ms on replay, versus 78.49 and 79.73 ms in the larger runtime. The compact cache fits the working set. The larger runtime has a smaller cache. These are local ranking times on a busy CPU. First-pass p95 reached 8.62 ms for compact ranking.

## Exact access to source weights

A separate 44,624-byte index records the layout of the original GGUF. Keep that file and its index together on the local machine. The index references the source by absolute path and checks file identity, size and modification time. Rebuild it after moving the source. An independent GGUF reader agreed on all 731 tensor ranges and one sampled row per tensor. Median lookup took 179 microseconds on the first pass and 4.62 microseconds on immediate replay. Replay had a 21.5 ms outlier. This retrieves original quantized bytes. It does not recover missing weights from the portable build.

```python
from tensor_shelf import Shelf
with Shelf("../fold-v1/shelf.json") as shelf:
    row = shelf.read("blk.26.attn_k.weight", 0)
```

## Simulation results

The first C++ simulation port missed a contact update after rotation. Its maximum single-step error was 0.0366. After correction the maximum was 4.44e-16 over 512 comparisons with the local Torch simulator. The planner samples 96 candidate plans per round for three rounds, retains ten elites and replans every ten steps. It sees exact state and knows the dynamics.

On 32 resets with a fixed goal, chasing the block succeeded 0 times, independent proposals 30 times and a proposal distribution derived from ten JEPA output rows 28 times. I kept independent proposals as the default. Median planning time was 15.07 ms. Success means reaching the pose at a check within 400 steps, within 0.078125 position units and 20 degrees. It need not stay there.

For three goals chosen through chat, 12 cue words appeared twice each. The initial planner reached 15 intended goals. Varying the seed at each replan and tracking selected goals explicitly gave 20 on those starts and 18 on a fresh set of 24 starts with reset seed 610351. The same cues picked the right label 22 times in each run. The fresh run tests new positions with familiar words. This is simulated state feedback only.

## Rebuild

Start from the existing Glimmer wide tables, relation scores and local WordNet archive. Use a fresh output directory. The offline steps need NumPy, gguf and the project evaluation environment. The simulation comparison needs the local simulator and CPU Torch. Source weights and binaries stay local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python fold_glimmer.py "$GGUF" ../fold-new
../blind/env/bin/python fold_eval.py ../fold-new ../wordnet.zip
python3 -S folded_space.py ../fold-new ../fold-new/chat.plc
python tensor_shelf.py build "$GGUF" ../fold-new/shelf.json
python tensor_shelf.py audit ../fold-new/shelf.json
python3 -S pack_portable.py ../fold-new/chat.plc ../portable-new
python3 -S restart_bench.py ../portable-new
g++ -O3 -std=c++17 -shared -fPIC push_plan.cpp -o ../push-v1.so
test -f ../push-prior.json || python push_control.py "$JEPA/weights/model.safetensors"
python push_eval.py "$JEPA"
python3 -S fold_bench.py
export PENLOGIC_FOLD=../fold-new/chat.plc
python3 -S fold_bench.py
python3 -S -m unittest test_fold test_space test_category_transfer
python push_language_eval.py "$JEPA" 610351
```

[Run logs](results/fold/) include the initial failed parity check and both development runs.
