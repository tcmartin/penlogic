# Measured results

Dev numbers use data I could look at; the blind stream (section 4) was written by a separate agent and scored once
at the freeze. Machine: 4 cores at load 35-45 from other agents the whole time, so every icl call got roughly a
tenth of a core and its 40-second anytime budget; timing-dependent results vary between runs (section 1 notes).

## 1. The icl stream (dev)

(filled in below as runs finish)

## 2. Weights that learn without forgetting: word categories across WordNet domains (bench/weights_stream.py A)

Setting: astra's 5-way, 2-shot word categorisation on the frozen Glimmer tables (penlogic/glimmer-v1), the
kernel-ridge classifier, 15 queries per episode. Stream stages = WordNet domains; training episodes use only
their labelled support sets; test episodes use groups never trained on (150 episodes = 2,250 decisions per
cell; words recur across episodes, so decisions are not independent and differences under about 1 point are
noise). "frozen" = astra's kernel.json weights, no consolidation.

### A1: sibling groups (astra's grouping), 3 domains with enough groups

| After stage | artifact | person | act |
|---|---:|---:|---:|
| frozen (no consolidation) | 50.4 | 60.5 | 45.2 |
| 1 artifact | 52.8 | 61.8 | 45.4 |
| 2 person | 53.5 | 63.0 | 44.9 |
| 3 act | **54.0** | **63.3** | **46.0** |
| same 3 stages, refit on the latest domain only | 51.3 | 63.2 | 45.2 |

(mixture + adapter, "both"). ACC 54.5% vs frozen 52.0%; BWT +0.8 points (learning later domains *raised*
artifact from 52.8 to 54.0); FWT +0.5. Refitting on the latest domain only forgets (BWT -0.6; artifact falls
back to 51.3 once person data replaces it). Mixture alone: ACC 53.5; adapter alone: 53.4; both: 54.5.

**Sequential = joint, checked.** After the last stage, the accumulated statistics of the sequential learner and a
learner trained once on all stages' episodes (shuffled) differ by at most 2e-13 (mixture Gram, max entry 296),
5e-14 (within-class scatter) and 1.5e-13 (between-class scatter); the mixture weights by 1.6e-15; the adapter's
subspace by 1.8e-15; test accuracy is identical and 100% of 1,800 sampled predictions agree. So forgetting of
the data is impossible by construction: the weights after any stream are the weights of training on all of it.

Cross-domain transfer (weights learned from one domain only, evaluated on each):

| Learned from | artifact | person | act |
|---|---:|---:|---:|
| none (frozen) | 50.4 | 60.5 | 45.2 |
| artifact | 52.8 | 61.8 (+1.3) | 45.4 (+0.2) |
| person | 50.7 (+0.3) | 62.8 | 44.3 (-0.9) |
| act | 51.3 (+0.9) | 63.2 (+2.7) | 45.2 |

Transfer to other domains is mostly positive but small (the adapter is 32 directions shared by all domains);
person -> act is slightly negative.

### A2: cousin groups (one level up), 5 domains: the harder case, and here the learned mixture hurts

Groups are all words under one grandparent synset, so more domains qualify (artifact, person, communication,
act, cognition; 14-23 training groups each). Final row (after all 5 stages), accuracy %:

| System | artifact | person | communication | act | cognition | ACC | BWT | FWT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen (astra's weights) | 40.8 | 43.2 | 51.5 | 45.5 | 56.3 | 47.5 | 0 | 0 |
| mixture only | 42.4 | 44.0 | 48.7 | 41.5 | 54.9 | 46.3 | -0.1 | -1.8 |
| adapter only | 41.7 | 43.2 | 51.1 | 46.0 | 56.8 | **47.8** | -0.1 | +0.5 |
| mixture + adapter | 42.4 | 43.6 | 48.2 | 42.6 | 56.2 | 46.6 | -0.9 | -1.1 |
| refit on latest domain only | 41.3 | 45.6 | 48.7 | 43.3 | 55.9 | 47.0 | -0.9 | -1.5 |

Sequential = joint again (statistics equal to 3e-13, identical predictions). But exactness only means nothing
learned is lost; it does not make the learned solution good for every domain. The 5 mixture weights refit on
artifact episodes move weight between Glimmer's tables in a way that costs communication and act 3-4 points, and
that damage is present from the first stage on (forward transfer, not forgetting). The adapter alone is the only
variant that helps on average here (+0.3). This is why the icl stream commits weights through the replay gate,
and why the next run below gates the deployed weights on seen domains' dev episodes.

## 3. The correlation bank and the 39-weight ridge scorer, streamed over SciQ topics (part B)

astra's SciQ features (features.npz, pooled.npz; questions split by astra's hash parts: parts 1+ train, part 0
test), streamed over 5 topic clusters (k-means on the question vectors). Scorer = ridge on the 38 features
(astra's fit(): per-question centring, regulariser 3% of the Gram diagonal) + the 512x512 bank's association
score (weight 0.5 / number of questions seen).

- Sequential vs joint: Gram matrices differ by 9e-13 (max entry 164,282), ridge weights by 5e-14, bank by 4e-7
  (float32 sums, max entry 1.43); the argmax answer is the same on 100% of the 2,082 test questions.
- Accuracy: final ACC 35.0% (chance 25%), BWT -1.0 point; refitting on the latest topic only: ACC 35.2%, BWT -0.7.
  Here topic order barely matters: 39 weights are too few to specialise, so the joint fit is not better than a
  single topic's fit, and "no forgetting of data" does not mean "each topic's best accuracy" (topic 1 went
  31.7 -> 30.0 as other topics were added). astra's own fit reaches 40.2% with cross-fitting; this simpler
  version (no cross-fitted bank feature) is lower.
