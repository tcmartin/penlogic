| kernel | workload | identical | CPU (agent's code) | GPU run | speedup: CPU-s / GPU run | CPU wall / GPU run | peak MB | card free min MB |
|---|---|---|---|---|---|---|---|---|
| typed.search | tasks 2000, depth 2 | 1999/1999 (1 overflow→CPU) | 7.53 CPU-s (40.55 s wall) | 2.559 s | 2.9x | 15.8x | 81 | 1229 |
| typed.search | tasks 300, depth 3 | 300/300 | 9.37 CPU-s (51.66 s wall) | 1.711 s | 5.5x | 30.2x | 80 | 1229 |
| typed.search | tasks 1000, depth 3 | 999/999 (1 overflow→CPU) | 33.10 CPU-s (173.62 s wall) | 6.244 s | 5.3x | 27.8x | 125 | 1165 |
| grids.search | tasks 399, depth 2, source train | 399/399 | 15.83 CPU-s (94.64 s wall) | 9.715 s | 1.6x | 9.7x | 157 | 1137 |
| grids.search | tasks 400, depth 2, source train-s0.jsonl | 400/400 | 10.47 CPU-s (60.85 s wall) | 10.315 s | 1.0x | 5.9x | 140 | 1137 |
| grids.search | tasks 60, depth 3, source train | 60/60 | 44.61 CPU-s (256.53 s wall) | 11.576 s | 3.9x | 22.2x | 161 | 1137 |
| grids.search | tasks 200, depth 3, source train-s0.jsonl | 200/200 | 78.40 CPU-s (395.81 s wall) | 49.816 s | 1.6x | 7.9x | 167 | 1135 |
| linalg.gram f64 | items 20000, note d=1792 fp64 vs agent SuffRidge.update | rel err 1.6e-15 | 3.46 CPU-s (7.41 s wall) | 0.490 s | 7.1x | 15.1x | 98 | 1135 |
| linalg.gram f32 | items 20000, note d=1792, fp32 on GPU vs fp64 CPU | rel err 7.8e-07 | 3.46 CPU-s (7.41 s wall) | 0.188 s | 18.4x | 39.3x | 125 | 1135 |
| linalg.ridge | items 1, note d=1792 vs SuffRidge.solve | rel err 3.6e-15 | 0.97 CPU-s (2.05 s wall) | 0.199 s | 4.9x | 10.3x | 81 | 1135 |
| linalg.ridge sweep | items 8, note d=1792, 8 lambdas | rel err 5.0e-15 | 7.66 CPU-s (15.47 s wall) | 1.486 s | 5.2x | 10.4x | 130 | 1135 |
| linalg.scatter | items 2000, note 2000 support sets x 10 rows, d=1792 vs Scatter.update | rel err 1.2e-14 | 410.89 CPU-s (1640.60 s wall) | 0.750 s | 547.7x | 2186.8x | 181 | 1107 |
| linalg.adapter | items 1, note d=1792 vs Scatter.adapter (|W|) | rel err 3.7e-13 | 48.73 CPU-s (98.24 s wall) | 0.478 s | 102.0x | 205.7x | 230 | 1085 |
| linalg.kernel_ridge | items 5000, note 10 support x 1792 vs kernel_ridge_predict per episode | rel err 3.9e-07 | 0.43 CPU-s (3.14 s wall) | 0.605 s | 0.7x | 5.2x | 154 | 1085 |
| linalg.rls | items 20000, note d=512, blocks of 256 (numpy reference) | rel err 1.0e-13 | 34.85 CPU-s (68.50 s wall) | 0.392 s | 89.0x | 174.9x | 41 | 1085 |
| hashed.score | items 50000, note 80 features x 80 classes, 2^22 table, numpy reference | rel err 3.7e-07 | 13.42 CPU-s (105.46 s wall) | 0.165 s | 81.3x | 639.4x | 163 | 1085 |
| text.ngram_counts | k 3 | True | 7.91 CPU-s (41.77 s wall) | 0.857 s | 9.2x | 48.7x | 163 | 1085 |
| text.ngram_counts | k 6 | True | 7.55 CPU-s (41.81 s wall) | 0.933 s | 8.1x | 44.8x | 163 | 1085 |
| text.ngram_counts | k 11 | True | 7.40 CPU-s (38.22 s wall) | 1.328 s | 5.6x | 28.8x | 163 | 1085 |
| text.ngram_counts | k 24 | True | 7.65 CPU-s (39.39 s wall) | 1.973 s | 3.9x | 20.0x | 163 | 1085 |
| text.bm25 | docs 20000, queries 500 | True |  CPU-s (62.71 s wall) | 0.163 s | n/a | 385.1x | 161 | 1085 |
| games.rollout | games 4096, steps 200 | True | 29.21 CPU-s ( s wall) | 0.695 s | 42.0x | n/a | 62 | 1230 |
