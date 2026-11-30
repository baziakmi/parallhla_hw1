# Barnes-Hut t-SNE gradient step - benchmark report

Generated 2026-11-29 13:29 on `micha-Lenovo-V15-G4-AMN` (8 usable cores). Times are best-of-N wall-clock seconds per phase.

## 0. Validation against the course reference

Relative L2 error (Z: relative error). The reference was computed with its own theta (column theta); 'direct' rows compare the exact O(n^2) sum with the reference, i.e. they show the reference's own Barnes-Hut approximation error.

| dataset | backend | p | theta | beta | F_attr | F_rep (BH) | Z (BH) | F_rep (direct) | Z (direct) |
|---|---|---|---|---|---|---|---|---|---|
| k49_norm_10NN | seq | 1 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | 1.465e-04 | 8.681e-05 |
| k49_norm_10NN | omp | 8 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | - | - |
| k49_norm_10NN | pthreads | 8 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | - | - |
| k49_norm_10NN | cilk | 8 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | - | - |
| com-Amazon | seq | 1 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| com-Amazon | omp | 8 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| com-Amazon | pthreads | 8 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| com-Amazon | cilk | 8 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| coPapersDBLP | seq | 1 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |
| coPapersDBLP | omp | 8 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |
| coPapersDBLP | pthreads | 8 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |
| coPapersDBLP | cilk | 8 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |

## 1. Thread scaling

### Graph `coPapersDBLP`  (n=540486, nnz(W)=30491458, nnz(P)=30491458, degree min/mean/max = 1/56.4/3299, perplexity 10, theta 0.5)

Degree skew max/mean = **58x**; unconverged/clamped rows = 540486.

**Total pipeline (steps 1-4), build `gcc`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 2.814 | 1 | 1 | 1 |
| omp | 1 | 2.679 | 1 | 1 | 1.05 |
| omp | 2 | 1.496 | 1.79 | 0.896 | 1.88 |
| omp | 4 | 0.999 | 2.68 | 0.67 | 2.82 |
| omp | 8 | 0.8411 | 3.18 | 0.398 | 3.35 |
| pthreads | 1 | 2.591 | 1 | 1 | 1.09 |
| pthreads | 2 | 1.488 | 1.74 | 0.871 | 1.89 |
| pthreads | 4 | 0.9751 | 2.66 | 0.664 | 2.89 |
| pthreads | 8 | 0.8474 | 3.06 | 0.382 | 3.32 |
| cilk | 1 | 2.364 | 1 | 1 | 1.19 |
| cilk | 2 | 1.299 | 1.82 | 0.91 | 2.17 |
| cilk | 4 | 0.833 | 2.84 | 0.709 | 3.38 |
| cilk | 8 | 0.7396 | 3.2 | 0.4 | 3.81 |


**Per-phase scaling at p=8** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| omp | 1a bisection | 0.2201 | 0.06383 | 3.45 | 0.431 | 0.189 | 7.6% |
| omp | 1b symmetrize | 0.9529 | 0.3318 | 2.87 | 0.359 | 0.255 | 39.5% |
| omp | 2 attraction | 0.1408 | 0.03189 | 4.41 | 0.552 | 0.116 | 3.8% |
| omp | 3a tree build | 0.354 | 0.1565 | 2.26 | 0.283 | 0.362 | 18.6% |
| omp | 3b centers of mass | 0.03028 | 0.02539 | 1.19 | 0.149 | 0.815 | 3.0% |
| omp | 3c BH walk+Z | 0.9777 | 0.2284 | 4.28 | 0.535 | 0.124 | 27.2% |
| omp | 4 gradient | 0.002869 | 0.003175 | 0.904 | 0.113 | 1.12 | 0.4% |
| omp | per-iteration (2+3a+3b+3c+4) | 1.506 | 0.4454 | 3.38 | 0.423 | 0.195 | 53.0% |
| pthreads | 1a bisection | 0.2135 | 0.06456 | 3.31 | 0.413 | 0.203 | 7.6% |
| pthreads | 1b symmetrize | 0.9187 | 0.33 | 2.78 | 0.348 | 0.268 | 38.9% |
| pthreads | 2 attraction | 0.1209 | 0.03232 | 3.74 | 0.468 | 0.163 | 3.8% |
| pthreads | 3a tree build | 0.3478 | 0.1632 | 2.13 | 0.266 | 0.393 | 19.3% |
| pthreads | 3b centers of mass | 0.02974 | 0.02556 | 1.16 | 0.145 | 0.839 | 3.0% |
| pthreads | 3c BH walk+Z | 0.9576 | 0.2287 | 4.19 | 0.523 | 0.13 | 27.0% |
| pthreads | 4 gradient | 0.002792 | 0.00302 | 0.925 | 0.116 | 1.09 | 0.4% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 1.459 | 0.4528 | 3.22 | 0.403 | 0.212 | 53.4% |
| cilk | 1a bisection | 0.2134 | 0.05964 | 3.58 | 0.447 | 0.177 | 8.1% |
| cilk | 1b symmetrize | 0.8719 | 0.3207 | 2.72 | 0.34 | 0.278 | 43.4% |
| cilk | 2 attraction | 0.1186 | 0.03057 | 3.88 | 0.485 | 0.152 | 4.1% |
| cilk | 3a tree build | 0.2193 | 0.1071 | 2.05 | 0.256 | 0.415 | 14.5% |
| cilk | 3b centers of mass | 0.06414 | 0.02256 | 2.84 | 0.355 | 0.259 | 3.1% |
| cilk | 3c BH walk+Z | 0.8741 | 0.196 | 4.46 | 0.558 | 0.113 | 26.5% |
| cilk | 4 gradient | 0.002677 | 0.003045 | 0.879 | 0.11 | 1.16 | 0.4% |
| cilk | per-iteration (2+3a+3b+3c+4) | 1.279 | 0.3593 | 3.56 | 0.445 | 0.178 | 48.6% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 27.9% | 25.6% |
| omp | 1 | 28.2% | 25.5% |
| omp | 8 | 44.3% | 40.8% |
| pthreads | 1 | 28.3% | 25.9% |
| pthreads | 8 | 45.2% | 41.7% |
| cilk | 1 | 24.5% | 22.2% |
| cilk | 8 | 39.8% | 36.1% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 248 | 7.13 | 16 | 44.4% | 371 | 4.95 |
| omp | 1 | 217 | 6.22 | 16 | 38.7% | 371 | 4.88 |
| omp | 8 | 956 | 27.4 | 15.1 | 181% | 371 | 9.11 |
| pthreads | 1 | 252 | 7.24 | 16 | 45.1% | 371 | 4.78 |
| pthreads | 8 | 943 | 27.1 | 15.1 | 179% | 371 | 9.13 |
| cilk | 1 | 257 | 7.38 | 16 | 46% | 371 | 4.36 |
| cilk | 8 | 998 | 28.6 | 15.1 | 189% | 371 | 7.82 |


**Total pipeline (steps 1-4), build `clang`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 2.451 | 1 | 1 | 1 |
| pthreads | 1 | 2.479 | 1 | 1 | 0.989 |
| pthreads | 2 | 1.426 | 1.74 | 0.869 | 1.72 |
| pthreads | 4 | 0.9395 | 2.64 | 0.66 | 2.61 |
| pthreads | 8 | 0.8163 | 3.04 | 0.38 | 3 |
| cilk | 1 | 2.364 | 1 | 1 | 1.04 |
| cilk | 2 | 1.31 | 1.8 | 0.902 | 1.87 |
| cilk | 4 | 0.8352 | 2.83 | 0.708 | 2.93 |
| cilk | 8 | 0.7491 | 3.16 | 0.395 | 3.27 |


**Per-phase scaling at p=8** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| pthreads | 1a bisection | 0.2166 | 0.06495 | 3.34 | 0.417 | 0.2 | 8.0% |
| pthreads | 1b symmetrize | 0.8689 | 0.3235 | 2.69 | 0.336 | 0.283 | 39.6% |
| pthreads | 2 attraction | 0.1178 | 0.03104 | 3.8 | 0.474 | 0.158 | 3.8% |
| pthreads | 3a tree build | 0.3608 | 0.1611 | 2.24 | 0.28 | 0.368 | 19.7% |
| pthreads | 3b centers of mass | 0.03086 | 0.02522 | 1.22 | 0.153 | 0.791 | 3.1% |
| pthreads | 3c BH walk+Z | 0.8809 | 0.2075 | 4.24 | 0.531 | 0.126 | 25.4% |
| pthreads | 4 gradient | 0.002719 | 0.002903 | 0.936 | 0.117 | 1.08 | 0.4% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 1.393 | 0.4279 | 3.26 | 0.407 | 0.208 | 52.4% |
| cilk | 1a bisection | 0.2132 | 0.06186 | 3.45 | 0.431 | 0.189 | 8.3% |
| cilk | 1b symmetrize | 0.8719 | 0.3225 | 2.7 | 0.338 | 0.28 | 43.0% |
| cilk | 2 attraction | 0.1184 | 0.03059 | 3.87 | 0.484 | 0.152 | 4.1% |
| cilk | 3a tree build | 0.2195 | 0.1066 | 2.06 | 0.257 | 0.412 | 14.2% |
| cilk | 3b centers of mass | 0.06265 | 0.02307 | 2.72 | 0.339 | 0.278 | 3.1% |
| cilk | 3c BH walk+Z | 0.8759 | 0.2013 | 4.35 | 0.544 | 0.12 | 26.9% |
| cilk | 4 gradient | 0.002804 | 0.003196 | 0.877 | 0.11 | 1.16 | 0.4% |
| cilk | per-iteration (2+3a+3b+3c+4) | 1.279 | 0.3648 | 3.51 | 0.438 | 0.183 | 48.7% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 29.3% | 26.8% |
| pthreads | 1 | 30.8% | 28.1% |
| pthreads | 8 | 47.3% | 43.6% |
| cilk | 1 | 24.4% | 22.1% |
| cilk | 8 | 39.2% | 35.5% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 260 | 7.45 | 16 | 46.5% | 371 | 4.37 |
| pthreads | 1 | 259 | 7.43 | 16 | 46.3% | 371 | 4.39 |
| pthreads | 8 | 982 | 28.2 | 15.1 | 186% | 371 | 8.28 |
| cilk | 1 | 258 | 7.39 | 16 | 46.1% | 371 | 4.37 |
| cilk | 8 | 997 | 28.6 | 15.1 | 189% | 371 | 8.03 |


### Graph `com-Amazon`  (n=334863, nnz(W)=1851744, nnz(P)=1851744, degree min/mean/max = 1/5.5/549, perplexity 10, theta 0.5)

Degree skew max/mean = **100x**; unconverged/clamped rows = 334863.

**Total pipeline (steps 1-4), build `gcc`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 1.036 | 1 | 1 | 1 |
| omp | 1 | 0.9939 | 1 | 1 | 1.04 |
| omp | 2 | 0.5503 | 1.81 | 0.903 | 1.88 |
| omp | 4 | 0.3562 | 2.79 | 0.698 | 2.91 |
| omp | 8 | 0.3058 | 3.25 | 0.406 | 3.39 |
| pthreads | 1 | 0.9691 | 1 | 1 | 1.07 |
| pthreads | 2 | 0.5475 | 1.77 | 0.885 | 1.89 |
| pthreads | 4 | 0.3559 | 2.72 | 0.681 | 2.91 |
| pthreads | 8 | 0.3067 | 3.16 | 0.395 | 3.38 |
| cilk | 1 | 0.8566 | 1 | 1 | 1.21 |
| cilk | 2 | 0.4657 | 1.84 | 0.92 | 2.22 |
| cilk | 4 | 0.2921 | 2.93 | 0.733 | 3.55 |
| cilk | 8 | 0.2641 | 3.24 | 0.405 | 3.92 |


**Per-phase scaling at p=8** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| omp | 1a bisection | 0.0168 | 0.006291 | 2.67 | 0.334 | 0.285 | 2.1% |
| omp | 1b symmetrize | 0.1238 | 0.07257 | 1.71 | 0.213 | 0.527 | 23.7% |
| omp | 2 attraction | 0.02238 | 0.006347 | 3.53 | 0.441 | 0.181 | 2.1% |
| omp | 3a tree build | 0.1668 | 0.06277 | 2.66 | 0.332 | 0.287 | 20.5% |
| omp | 3b centers of mass | 0.01312 | 0.009871 | 1.33 | 0.166 | 0.717 | 3.2% |
| omp | 3c BH walk+Z | 0.6493 | 0.1462 | 4.44 | 0.555 | 0.114 | 47.8% |
| omp | 4 gradient | 0.001678 | 0.001798 | 0.933 | 0.117 | 1.08 | 0.6% |
| omp | per-iteration (2+3a+3b+3c+4) | 0.8533 | 0.227 | 3.76 | 0.47 | 0.161 | 74.2% |
| pthreads | 1a bisection | 0.01623 | 0.006264 | 2.59 | 0.324 | 0.298 | 2.0% |
| pthreads | 1b symmetrize | 0.1228 | 0.07435 | 1.65 | 0.206 | 0.549 | 24.2% |
| pthreads | 2 attraction | 0.02165 | 0.00635 | 3.41 | 0.426 | 0.192 | 2.1% |
| pthreads | 3a tree build | 0.1684 | 0.06913 | 2.44 | 0.304 | 0.326 | 22.5% |
| pthreads | 3b centers of mass | 0.01248 | 0.01029 | 1.21 | 0.152 | 0.799 | 3.4% |
| pthreads | 3c BH walk+Z | 0.6258 | 0.1384 | 4.52 | 0.565 | 0.11 | 45.1% |
| pthreads | 4 gradient | 0.001701 | 0.001897 | 0.897 | 0.112 | 1.13 | 0.6% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 0.8301 | 0.2261 | 3.67 | 0.459 | 0.168 | 73.7% |
| cilk | 1a bisection | 0.01708 | 0.005199 | 3.28 | 0.411 | 0.205 | 2.0% |
| cilk | 1b symmetrize | 0.106 | 0.07092 | 1.49 | 0.187 | 0.622 | 26.9% |
| cilk | 2 attraction | 0.02093 | 0.005781 | 3.62 | 0.452 | 0.173 | 2.2% |
| cilk | 3a tree build | 0.1054 | 0.04028 | 2.62 | 0.327 | 0.294 | 15.3% |
| cilk | 3b centers of mass | 0.02276 | 0.009945 | 2.29 | 0.286 | 0.357 | 3.8% |
| cilk | 3c BH walk+Z | 0.5828 | 0.1301 | 4.48 | 0.56 | 0.112 | 49.3% |
| cilk | 4 gradient | 0.001682 | 0.001858 | 0.906 | 0.113 | 1.12 | 0.7% |
| cilk | per-iteration (2+3a+3b+3c+4) | 0.7336 | 0.188 | 3.9 | 0.488 | 0.15 | 71.2% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 22.0% | 21.5% |
| omp | 1 | 21.7% | 21.1% |
| omp | 8 | 33.2% | 32.0% |
| pthreads | 1 | 22.4% | 21.8% |
| pthreads | 8 | 36.5% | 35.1% |
| cilk | 1 | 18.0% | 17.5% |
| cilk | 8 | 27.8% | 26.7% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 88.7 | 3.13 | 16 | 19.5% | 360 | 5.57 |
| omp | 1 | 82.7 | 2.91 | 16 | 18.2% | 360 | 5.39 |
| omp | 8 | 292 | 10.3 | 15.1 | 67.9% | 360 | 9.7 |
| pthreads | 1 | 85.5 | 3.01 | 16 | 18.8% | 360 | 5.19 |
| pthreads | 8 | 292 | 10.3 | 15.1 | 67.8% | 360 | 9.19 |
| cilk | 1 | 88.5 | 3.12 | 16 | 19.4% | 360 | 4.84 |
| cilk | 8 | 320 | 11.3 | 15.1 | 74.5% | 360 | 8.64 |


**Total pipeline (steps 1-4), build `clang`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 0.8999 | 1 | 1 | 1 |
| pthreads | 1 | 0.9214 | 1 | 1 | 0.977 |
| pthreads | 2 | 0.5263 | 1.75 | 0.875 | 1.71 |
| pthreads | 4 | 0.3398 | 2.71 | 0.678 | 2.65 |
| pthreads | 8 | 0.2958 | 3.11 | 0.389 | 3.04 |
| cilk | 1 | 0.8544 | 1 | 1 | 1.05 |
| cilk | 2 | 0.4642 | 1.84 | 0.92 | 1.94 |
| cilk | 4 | 0.2936 | 2.91 | 0.727 | 3.06 |
| cilk | 8 | 0.2587 | 3.3 | 0.413 | 3.48 |


**Per-phase scaling at p=8** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| pthreads | 1a bisection | 0.01712 | 0.006293 | 2.72 | 0.34 | 0.277 | 2.1% |
| pthreads | 1b symmetrize | 0.119 | 0.07255 | 1.64 | 0.205 | 0.554 | 24.5% |
| pthreads | 2 attraction | 0.02082 | 0.006123 | 3.4 | 0.425 | 0.193 | 2.1% |
| pthreads | 3a tree build | 0.1668 | 0.06912 | 2.41 | 0.302 | 0.331 | 23.4% |
| pthreads | 3b centers of mass | 0.01274 | 0.01027 | 1.24 | 0.155 | 0.778 | 3.5% |
| pthreads | 3c BH walk+Z | 0.5832 | 0.1296 | 4.5 | 0.562 | 0.111 | 43.8% |
| pthreads | 4 gradient | 0.00171 | 0.001829 | 0.935 | 0.117 | 1.08 | 0.6% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 0.7853 | 0.217 | 3.62 | 0.452 | 0.173 | 73.3% |
| cilk | 1a bisection | 0.01684 | 0.005306 | 3.17 | 0.397 | 0.217 | 2.1% |
| cilk | 1b symmetrize | 0.1053 | 0.0708 | 1.49 | 0.186 | 0.625 | 27.4% |
| cilk | 2 attraction | 0.02078 | 0.005819 | 3.57 | 0.446 | 0.177 | 2.2% |
| cilk | 3a tree build | 0.1055 | 0.04012 | 2.63 | 0.329 | 0.292 | 15.5% |
| cilk | 3b centers of mass | 0.02266 | 0.009962 | 2.27 | 0.284 | 0.36 | 3.9% |
| cilk | 3c BH walk+Z | 0.5816 | 0.1248 | 4.66 | 0.582 | 0.102 | 48.3% |
| cilk | 4 gradient | 0.001698 | 0.001814 | 0.936 | 0.117 | 1.08 | 0.7% |
| cilk | per-iteration (2+3a+3b+3c+4) | 0.7322 | 0.1826 | 4.01 | 0.501 | 0.142 | 70.6% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 22.1% | 21.5% |
| pthreads | 1 | 23.5% | 22.9% |
| pthreads | 8 | 38.0% | 36.6% |
| cilk | 1 | 18.1% | 17.5% |
| cilk | 8 | 28.6% | 27.4% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 92.7 | 3.27 | 16 | 20.4% | 360 | 4.86 |
| pthreads | 1 | 88.9 | 3.13 | 16 | 19.5% | 360 | 4.84 |
| pthreads | 8 | 302 | 10.7 | 15.1 | 70.4% | 360 | 8.6 |
| cilk | 1 | 89.1 | 3.14 | 16 | 19.6% | 360 | 4.83 |
| cilk | 8 | 318 | 11.2 | 15.1 | 74% | 360 | 8.29 |


### Graph `k49_norm_10NN`  (n=38547, nnz(W)=618158, nnz(P)=618158, degree min/mean/max = 10/16.0/551, perplexity 10, theta 0.5)

Degree skew max/mean = **34x**; unconverged/clamped rows = 4449.

**Total pipeline (steps 1-4), build `gcc`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 0.1786 | 1 | 1 | 1 |
| omp | 1 | 0.1943 | 1 | 1 | 0.92 |
| omp | 2 | 0.107 | 1.81 | 0.907 | 1.67 |
| omp | 4 | 0.06535 | 2.97 | 0.743 | 2.73 |
| omp | 8 | 0.05926 | 3.28 | 0.41 | 3.01 |
| pthreads | 1 | 0.1863 | 1 | 1 | 0.959 |
| pthreads | 2 | 0.106 | 1.76 | 0.878 | 1.68 |
| pthreads | 4 | 0.07399 | 2.52 | 0.629 | 2.41 |
| pthreads | 8 | 0.05997 | 3.11 | 0.388 | 2.98 |
| cilk | 1 | 0.1882 | 1 | 1 | 0.949 |
| cilk | 2 | 0.1047 | 1.8 | 0.899 | 1.71 |
| cilk | 4 | 0.05759 | 3.27 | 0.817 | 3.1 |
| cilk | 8 | 0.05025 | 3.75 | 0.468 | 3.55 |


**Per-phase scaling at p=8** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| omp | 1a bisection | 0.09217 | 0.02303 | 4 | 0.5 | 0.143 | 38.9% |
| omp | 1b symmetrize | 0.02747 | 0.01801 | 1.53 | 0.191 | 0.606 | 30.4% |
| omp | 2 attraction | 0.002177 | 0.0007383 | 2.95 | 0.369 | 0.245 | 1.2% |
| omp | 3a tree build | 0.006179 | 0.002999 | 2.06 | 0.258 | 0.412 | 5.1% |
| omp | 3b centers of mass | 0.000681 | 0.0002551 | 2.67 | 0.334 | 0.285 | 0.4% |
| omp | 3c BH walk+Z | 0.06544 | 0.01411 | 4.64 | 0.58 | 0.104 | 23.8% |
| omp | 4 gradient | 0.0001392 | 0.0001177 | 1.18 | 0.148 | 0.824 | 0.2% |
| omp | per-iteration (2+3a+3b+3c+4) | 0.07461 | 0.01822 | 4.09 | 0.512 | 0.136 | 30.7% |
| pthreads | 1a bisection | 0.08774 | 0.02309 | 3.8 | 0.475 | 0.158 | 38.5% |
| pthreads | 1b symmetrize | 0.02623 | 0.01484 | 1.77 | 0.221 | 0.504 | 24.8% |
| pthreads | 2 attraction | 0.00222 | 0.000864 | 2.57 | 0.321 | 0.302 | 1.4% |
| pthreads | 3a tree build | 0.005881 | 0.006069 | 0.969 | 0.121 | 1.04 | 10.1% |
| pthreads | 3b centers of mass | 0.0006405 | 0.0006431 | 0.996 | 0.124 | 1 | 1.1% |
| pthreads | 3c BH walk+Z | 0.0634 | 0.01432 | 4.43 | 0.554 | 0.115 | 23.9% |
| pthreads | 4 gradient | 0.0001492 | 0.0001441 | 1.04 | 0.129 | 0.96 | 0.2% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 0.07229 | 0.02204 | 3.28 | 0.41 | 0.206 | 36.7% |
| cilk | 1a bisection | 0.09377 | 0.02299 | 4.08 | 0.51 | 0.137 | 45.7% |
| cilk | 1b symmetrize | 0.02601 | 0.01235 | 2.11 | 0.263 | 0.4 | 24.6% |
| cilk | 2 attraction | 0.002174 | 0.0006176 | 3.52 | 0.44 | 0.182 | 1.2% |
| cilk | 3a tree build | 0.005582 | 0.001794 | 3.11 | 0.389 | 0.224 | 3.6% |
| cilk | 3b centers of mass | 0.00106 | 0.0002671 | 3.97 | 0.496 | 0.145 | 0.5% |
| cilk | 3c BH walk+Z | 0.05948 | 0.01212 | 4.91 | 0.614 | 0.09 | 24.1% |
| cilk | 4 gradient | 0.000156 | 0.0001169 | 1.33 | 0.167 | 0.714 | 0.2% |
| cilk | per-iteration (2+3a+3b+3c+4) | 0.06845 | 0.01491 | 4.59 | 0.574 | 0.106 | 29.7% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 7.8% | 7.6% |
| omp | 1 | 9.5% | 9.2% |
| omp | 8 | 18.7% | 17.9% |
| pthreads | 1 | 9.3% | 9.0% |
| pthreads | 8 | 31.9% | 30.5% |
| cilk | 1 | 10.0% | 9.7% |
| cilk | 8 | 14.5% | 13.8% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 306 | 9.33 | 16 | 58.2% | 278 | 6.2 |
| omp | 1 | 284 | 8.66 | 16 | 54% | 278 | 6.11 |
| omp | 8 | 837 | 25.5 | 15.1 | 169% | 278 | 10.5 |
| pthreads | 1 | 278 | 8.49 | 16 | 52.9% | 278 | 5.92 |
| pthreads | 8 | 715 | 21.8 | 15.1 | 144% | 278 | 10.7 |
| cilk | 1 | 284 | 8.67 | 16 | 54% | 278 | 5.56 |
| cilk | 8 | 1e+03 | 30.5 | 15.1 | 202% | 278 | 9.05 |


**Total pipeline (steps 1-4), build `clang`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 0.1704 | 1 | 1 | 1 |
| pthreads | 1 | 0.1722 | 1 | 1 | 0.99 |
| pthreads | 2 | 0.09547 | 1.8 | 0.902 | 1.78 |
| pthreads | 4 | 0.06938 | 2.48 | 0.62 | 2.46 |
| pthreads | 8 | 0.06257 | 2.75 | 0.344 | 2.72 |
| cilk | 1 | 0.1804 | 1 | 1 | 0.944 |
| cilk | 2 | 0.1014 | 1.78 | 0.89 | 1.68 |
| cilk | 4 | 0.07161 | 2.52 | 0.63 | 2.38 |
| cilk | 8 | 0.05845 | 3.09 | 0.386 | 2.92 |


**Per-phase scaling at p=8** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| pthreads | 1a bisection | 0.08925 | 0.02648 | 3.37 | 0.421 | 0.196 | 42.3% |
| pthreads | 1b symmetrize | 0.02047 | 0.01339 | 1.53 | 0.191 | 0.604 | 21.4% |
| pthreads | 2 attraction | 0.002023 | 0.0008222 | 2.46 | 0.307 | 0.322 | 1.3% |
| pthreads | 3a tree build | 0.004694 | 0.006782 | 0.692 | 0.0865 | 1.51 | 10.8% |
| pthreads | 3b centers of mass | 0.0006264 | 0.0007319 | 0.856 | 0.107 | 1.19 | 1.2% |
| pthreads | 3c BH walk+Z | 0.05498 | 0.01423 | 3.86 | 0.483 | 0.153 | 22.7% |
| pthreads | 4 gradient | 0.0001225 | 0.0001415 | 0.866 | 0.108 | 1.18 | 0.2% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 0.06245 | 0.02271 | 2.75 | 0.344 | 0.273 | 36.3% |
| cilk | 1a bisection | 0.0954 | 0.02702 | 3.53 | 0.441 | 0.181 | 46.2% |
| cilk | 1b symmetrize | 0.02056 | 0.014 | 1.47 | 0.184 | 0.636 | 24.0% |
| cilk | 2 attraction | 0.002032 | 0.0007381 | 2.75 | 0.344 | 0.272 | 1.3% |
| cilk | 3a tree build | 0.00525 | 0.001991 | 2.64 | 0.33 | 0.291 | 3.4% |
| cilk | 3b centers of mass | 0.001042 | 0.0003172 | 3.29 | 0.411 | 0.205 | 0.5% |
| cilk | 3c BH walk+Z | 0.05601 | 0.01426 | 3.93 | 0.491 | 0.148 | 24.4% |
| cilk | 4 gradient | 0.000144 | 0.0001228 | 1.17 | 0.147 | 0.832 | 0.2% |
| cilk | per-iteration (2+3a+3b+3c+4) | 0.06448 | 0.01743 | 3.7 | 0.462 | 0.166 | 29.8% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 8.1% | 7.8% |
| pthreads | 1 | 8.8% | 8.5% |
| pthreads | 8 | 34.6% | 33.1% |
| cilk | 1 | 10.1% | 9.8% |
| cilk | 8 | 13.9% | 13.2% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 316 | 9.63 | 16 | 60% | 278 | 5.1 |
| pthreads | 1 | 306 | 9.32 | 16 | 58.1% | 278 | 5.14 |
| pthreads | 8 | 752 | 22.9 | 15.1 | 151% | 278 | 10.6 |
| cilk | 1 | 304 | 9.28 | 16 | 57.8% | 278 | 5.23 |
| cilk | 8 | 837 | 25.5 | 15.1 | 169% | 278 | 10.7 |


## 2. Load balancing: schedule and chunk size (skewed graphs)

### `coPapersDBLP`  (relative to `dynamic/16`, lower is better; >1 means slower)

| backend | sched/chunk | 1a | 1b | 2 | 3c | total [s] |
|---|---|---|---|---|---|---|
| omp | dynamic/16 | 1 | 1 | 1 | 1 | 0.8767 |
| omp | dynamic/256 | 0.891 | 1.02 | 0.922 | 1.01 | 0.8871 |
| omp | dynamic/64 | 0.913 | 0.996 | 0.958 | 0.983 | 0.8624 |
| omp | guided/16 | 1.09 | 1.1 | 1.33 | 0.972 | 0.9144 |
| omp | guided/256 | 1.13 | 1.08 | 1.49 | 0.976 | 0.918 |
| omp | guided/64 | 1.08 | 1.12 | 1.21 | 0.941 | 0.9321 |
| omp | static/16 | 1.07 | 1.06 | 1.06 | 0.997 | 0.9008 |
| pthreads | dynamic/16 | 1 | 1 | 1 | 1 | 0.8607 |
| pthreads | dynamic/256 | 0.866 | 0.982 | 0.944 | 0.959 | 0.8327 |
| pthreads | dynamic/64 | 0.939 | 0.989 | 0.983 | 0.98 | 0.8477 |
| pthreads | guided/16 | 0.873 | 0.979 | 0.948 | 0.96 | 0.8333 |
| pthreads | guided/256 | 0.85 | 0.975 | 0.948 | 0.984 | 0.8404 |
| pthreads | guided/64 | 0.889 | 0.981 | 0.947 | 1.01 | 0.8467 |
| pthreads | static/16 | 1.09 | 1.06 | 1.2 | 1 | 0.8952 |
| cilk | dynamic/16 | 1 | 1 | 1 | 1 | 0.7488 |
| cilk | dynamic/256 | 1.01 | 1 | 1 | 0.997 | 0.7492 |
| cilk | dynamic/64 | 1 | 1.01 | 1 | 1.02 | 0.7547 |
| cilk | guided/16 | 1.01 | 1.01 | 1 | 1.04 | 0.76 |
| cilk | guided/256 | 1.02 | 1 | 0.997 | 0.994 | 0.7483 |
| cilk | guided/64 | 1.02 | 0.997 | 1 | 1.01 | 0.7497 |
| cilk | static/16 | 1.27 | 1.09 | 1.37 | 1.06 | 0.8165 |


### `com-Amazon`  (relative to `dynamic/16`, lower is better; >1 means slower)

| backend | sched/chunk | 1a | 1b | 2 | 3c | total [s] |
|---|---|---|---|---|---|---|
| omp | dynamic/16 | 1 | 1 | 1 | 1 | 0.4339 |
| omp | dynamic/256 | 0.578 | 0.911 | 0.695 | 0.991 | 0.4005 |
| omp | dynamic/64 | 0.548 | 0.967 | 0.974 | 0.992 | 0.432 |
| omp | guided/16 | 0.37 | 0.683 | 0.614 | 0.868 | 0.3019 |
| omp | guided/256 | 0.367 | 0.683 | 0.612 | 0.889 | 0.3041 |
| omp | guided/64 | 0.366 | 0.686 | 0.62 | 0.837 | 0.2947 |
| omp | static/16 | 0.378 | 0.716 | 0.633 | 0.934 | 0.32 |
| pthreads | dynamic/16 | 1 | 1 | 1 | 1 | 0.3265 |
| pthreads | dynamic/256 | 0.429 | 0.906 | 0.818 | 1.01 | 0.311 |
| pthreads | dynamic/64 | 0.485 | 0.919 | 0.854 | 1.04 | 0.3169 |
| pthreads | guided/16 | 0.42 | 0.899 | 0.809 | 0.972 | 0.3041 |
| pthreads | guided/256 | 0.413 | 0.908 | 0.798 | 0.981 | 0.3065 |
| pthreads | guided/64 | 0.41 | 0.903 | 0.806 | 1.02 | 0.3116 |
| pthreads | static/16 | 0.41 | 0.903 | 0.8 | 1 | 0.3084 |
| cilk | dynamic/16 | 1 | 1 | 1 | 1 | 0.2664 |
| cilk | dynamic/256 | 1.02 | 1.01 | 0.964 | 1 | 0.2672 |
| cilk | dynamic/64 | 0.995 | 1.01 | 0.961 | 1 | 0.2672 |
| cilk | guided/16 | 0.991 | 0.983 | 1 | 1 | 0.2657 |
| cilk | guided/256 | 0.985 | 0.978 | 0.98 | 1 | 0.2646 |
| cilk | guided/64 | 1 | 0.982 | 0.977 | 0.999 | 0.2647 |
| cilk | static/16 | 0.945 | 0.954 | 0.979 | 1.04 | 0.2678 |


## 3. Crossover: Barnes-Hut (3a+3b+3c) vs direct O(n^2) repulsion

Interpolated crossover n (BH becomes faster than direct; theta=0.5):

| backend | p | crossover n |
|---|---|---|
| seq | 1 | <= 250 |
| omp | 1 | 260 |
| omp | 8 | 406 |
| pthreads | 1 | <= 250 |
| pthreads | 8 | 1702 |
| cilk | 1 | <= 250 |
| cilk | 8 | 335 |


| backend | p | n | BH [s] | direct [s] | direct/BH |
|---|---|---|---|---|---|
| seq | 1 | 250 | 0.0001783 | 0.0001934 | 1.08 |
| seq | 1 | 500 | 0.0004257 | 0.0007295 | 1.71 |
| seq | 1 | 1000 | 0.0009835 | 0.00295 | 3 |
| seq | 1 | 2000 | 0.002193 | 0.0118 | 5.38 |
| seq | 1 | 4000 | 0.004811 | 0.04719 | 9.81 |
| seq | 1 | 8000 | 0.01047 | 0.189 | 18 |
| seq | 1 | 16000 | 0.02312 | 0.7559 | 32.7 |
| seq | 1 | 32000 | 0.05025 | 3.023 | 60.2 |
| omp | 1 | 250 | 0.0001879 | 0.0001825 | 0.971 |
| omp | 1 | 500 | 0.0004484 | 0.000742 | 1.65 |
| omp | 1 | 1000 | 0.001006 | 0.002957 | 2.94 |
| omp | 1 | 2000 | 0.002228 | 0.01186 | 5.32 |
| omp | 1 | 4000 | 0.00487 | 0.04716 | 9.68 |
| omp | 1 | 8000 | 0.01057 | 0.1889 | 17.9 |
| omp | 1 | 16000 | 0.02302 | 0.7552 | 32.8 |
| omp | 1 | 32000 | 0.05061 | 3.027 | 59.8 |
| omp | 8 | 250 | 0.0001115 | 5.601e-05 | 0.502 |
| omp | 8 | 500 | 0.0001525 | 0.0002046 | 1.34 |
| omp | 8 | 1000 | 0.000281 | 0.0007828 | 2.79 |
| omp | 8 | 2000 | 0.0005214 | 0.003148 | 6.04 |
| omp | 8 | 4000 | 0.001059 | 0.01254 | 11.8 |
| omp | 8 | 8000 | 0.002264 | 0.05021 | 22.2 |
| omp | 8 | 16000 | 0.004954 | 0.2012 | 40.6 |
| omp | 8 | 32000 | 0.01085 | 0.8212 | 75.7 |
| pthreads | 1 | 250 | 0.0001769 | 0.0001834 | 1.04 |
| pthreads | 1 | 500 | 0.0004284 | 0.0007418 | 1.73 |
| pthreads | 1 | 1000 | 0.001002 | 0.00297 | 2.96 |
| pthreads | 1 | 2000 | 0.002201 | 0.01181 | 5.37 |
| pthreads | 1 | 4000 | 0.004761 | 0.04715 | 9.9 |
| pthreads | 1 | 8000 | 0.01049 | 0.1887 | 18 |
| pthreads | 1 | 16000 | 0.02287 | 0.755 | 33 |
| pthreads | 1 | 32000 | 0.05061 | 3.026 | 59.8 |
| pthreads | 8 | 250 | 0.001654 | 8.394e-05 | 0.0508 |
| pthreads | 8 | 500 | 0.001736 | 0.000236 | 0.136 |
| pthreads | 8 | 1000 | 0.002073 | 0.0008274 | 0.399 |
| pthreads | 8 | 2000 | 0.002403 | 0.003173 | 1.32 |
| pthreads | 8 | 4000 | 0.00326 | 0.01258 | 3.86 |
| pthreads | 8 | 8000 | 0.004383 | 0.05024 | 11.5 |
| pthreads | 8 | 16000 | 0.007538 | 0.201 | 26.7 |
| pthreads | 8 | 32000 | 0.0137 | 0.8246 | 60.2 |
| cilk | 1 | 250 | 0.0001792 | 0.0001825 | 1.02 |
| cilk | 1 | 500 | 0.0004369 | 0.0007339 | 1.68 |
| cilk | 1 | 1000 | 0.001017 | 0.002993 | 2.94 |
| cilk | 1 | 2000 | 0.002239 | 0.01179 | 5.26 |
| cilk | 1 | 4000 | 0.004831 | 0.04719 | 9.77 |
| cilk | 1 | 8000 | 0.01049 | 0.1886 | 18 |
| cilk | 1 | 16000 | 0.02263 | 0.7554 | 33.4 |
| cilk | 1 | 32000 | 0.04905 | 3.026 | 61.7 |
| cilk | 8 | 250 | 8.925e-05 | 7.598e-05 | 0.851 |
| cilk | 8 | 500 | 0.0001702 | 0.0002124 | 1.25 |
| cilk | 8 | 1000 | 0.000326 | 0.0008025 | 2.46 |
| cilk | 8 | 2000 | 0.0006112 | 0.003225 | 5.28 |
| cilk | 8 | 4000 | 0.001143 | 0.01265 | 11.1 |
| cilk | 8 | 8000 | 0.002292 | 0.05021 | 21.9 |
| cilk | 8 | 16000 | 0.004872 | 0.201 | 41.3 |
| cilk | 8 | 32000 | 0.01058 | 0.8238 | 77.9 |


## 4. Pthreads runtime: mutex vs atomics dispenser, spin vs blocking barrier

### `k49_norm_10NN`

| p | dispenser/spin | 1a | 2 | 3a | 3b | 3c | total |
|---|---|---|---|---|---|---|---|
| 2 | atomics/spin=0 | 0.04473 | 0.001247 | 0.00465 | 0.0005372 | 0.03251 | 0.1017 |
| 2 | atomics/spin=2000 | 0.04452 | 0.001317 | 0.004021 | 0.000361 | 0.03254 | 0.1012 |
| 2 | atomics/spin=default | 0.04525 | 0.001306 | 0.003006 | 0.0003579 | 0.03281 | 0.1017 |
| 2 | mutex/spin=0 | 0.04194 | 0.001155 | 0.004031 | 0.0004929 | 0.0294 | 0.09122 |
| 2 | mutex/spin=2000 | 0.04503 | 0.001308 | 0.004094 | 0.0003908 | 0.03232 | 0.1021 |
| 2 | mutex/spin=default | 0.043 | 0.001367 | 0.004575 | 0.0005325 | 0.0325 | 0.09672 |
| 4 | atomics/spin=0 | 0.02912 | 0.000766 | 0.003642 | 0.0004444 | 0.01933 | 0.06851 |
| 4 | atomics/spin=2000 | 0.02607 | 0.0009041 | 0.002488 | 0.0003145 | 0.01804 | 0.06221 |
| 4 | atomics/spin=default | 0.02612 | 0.0007969 | 0.002626 | 0.0002611 | 0.01795 | 0.06214 |
| 4 | mutex/spin=0 | 0.0255 | 0.0009212 | 0.003579 | 0.0004862 | 0.01907 | 0.06604 |
| 4 | mutex/spin=2000 | 0.0253 | 0.0008465 | 0.004075 | 0.0004065 | 0.01674 | 0.06282 |
| 4 | mutex/spin=default | 0.02921 | 0.001021 | 0.003775 | 0.0004423 | 0.01899 | 0.06948 |
| 8 | atomics/spin=0 | 0.02072 | 0.0007118 | 0.003194 | 0.0005051 | 0.01248 | 0.05035 |
| 8 | atomics/spin=2000 | 0.0205 | 0.0006748 | 0.002478 | 0.0003251 | 0.01234 | 0.0485 |
| 8 | atomics/spin=default | 0.02056 | 0.0006706 | 0.002552 | 0.0003212 | 0.01257 | 0.04886 |
| 8 | mutex/spin=0 | 0.02182 | 0.0007669 | 0.005156 | 0.0005667 | 0.01364 | 0.05732 |
| 8 | mutex/spin=2000 | 0.02421 | 0.0008427 | 0.007648 | 0.0005289 | 0.01565 | 0.06628 |
| 8 | mutex/spin=default | 0.02204 | 0.0009226 | 0.005935 | 0.0009566 | 0.01394 | 0.06041 |


Barrier-heavy phases are 3a and 3b (about 6 barriers per tree level); chunk-heavy phases are 1a, 2 and 3c.

## 5. Attainable memory bandwidth (STREAM triad)

| threads | GB/s |
|---|---|
| 1 | 16.05 |
| 2 | 18.23 |
| 4 | 16.48 |
| 8 | 15.14 |

