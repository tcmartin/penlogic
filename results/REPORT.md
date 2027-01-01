| kernel | workload | identical | CPU (agent's code) | GPU run | speedup (CPU-s / GPU run) | peak MB | card free min MB |
|---|---|---|---|---|---|---|---|
| typed.search | tasks 2000, depth 2 | 1999/1999 (1 overflow→CPU) | 7.53 CPU-s (40.55 s wall) | 2.133 s | 3.5x | 140 | 1213 |
| typed.search | tasks 300, depth 3 | 300/300 | 9.37 CPU-s (51.66 s wall) | 1.168 s | 8.0x | 196 | 1165 |
