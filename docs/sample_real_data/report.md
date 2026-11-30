> **Sample output on the REAL course datasets, produced on a single-core VM** (`--threads 1,2`). Validation (section 0), the sequential phase profile
> and the sequential crossover are physical; p=2 numbers are time-sliced on one core and are NOT scaling data. Plots shown are a subset.

# Barnes-Hut t-SNE gradient step - benchmark report

Generated 2026-11-28 08:47 on `vm` (1 usable cores). Times are best-of-N wall-clock seconds per phase.

> **Note:** this machine exposes a single core; thread-scaling numbers below are NOT meaningful (threads are time-sliced). Run on the target node for real scaling data.

## 0. Validation against the course reference

Relative L2 error (Z: relative error). The reference was computed with its own theta (column theta); 'direct' rows compare the exact O(n^2) sum with the reference, i.e. they show the reference's own Barnes-Hut approximation error.

| dataset | backend | p | theta | beta | F_attr | F_rep (BH) | Z (BH) | F_rep (direct) | Z (direct) |
|---|---|---|---|---|---|---|---|---|---|
| k49_norm_10NN | seq | 1 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | 1.465e-04 | 8.681e-05 |
| k49_norm_10NN | omp | 4 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | - | - |
| k49_norm_10NN | pthreads | 4 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | - | - |
| k49_norm_10NN | cilk | 4 | 0.1 | 3.279e-07 | 4.547e-07 | 3.976e-04 | 3.016e-04 | - | - |
| com-Amazon | seq | 1 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| com-Amazon | omp | 4 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| com-Amazon | pthreads | 4 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| com-Amazon | cilk | 4 | 0.1 | 0.000e+00 | 0.000e+00 | 2.253e-04 | 2.100e-04 | - | - |
| coPapersDBLP | seq | 1 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |
| coPapersDBLP | omp | 4 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |
| coPapersDBLP | pthreads | 4 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |
| coPapersDBLP | cilk | 4 | 0.1 | 0.000e+00 | 0.000e+00 | 1.698e-04 | 1.576e-04 | - | - |

## 1. Thread scaling

### Graph `coPapersDBLP`  (n=540486, nnz(W)=30491458, nnz(P)=30491458, degree min/mean/max = 1/56.4/3299, perplexity 10, theta 0.5)

Degree skew max/mean = **58x**; unconverged/clamped rows = 540486.

**Total pipeline (steps 1-4), build `gcc`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 2.406 | 1 | 1 | 1 |
| omp | 1 | 2.194 | 1 | 1 | 1.1 |
| omp | 2 | 2.057 | 1.07 | 0.533 | 1.17 |
| pthreads | 1 | 2.071 | 1 | 1 | 1.16 |
| pthreads | 2 | 2.093 | 0.99 | 0.495 | 1.15 |
| cilk | 1 | 1.899 | 1 | 1 | 1.27 |
| cilk | 2 | 1.993 | 0.953 | 0.476 | 1.21 |


**Per-phase scaling at p=2** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| omp | 1a bisection | 0.1942 | 0.1634 | 1.19 | 0.594 | 0.683 | 7.9% |
| omp | 1b symmetrize | 0.8625 | 0.7506 | 1.15 | 0.575 | 0.74 | 36.5% |
| omp | 2 attraction | 0.0889 | 0.0924 | 0.962 | 0.481 | 1.08 | 4.5% |
| omp | 3a tree build | 0.1669 | 0.1715 | 0.973 | 0.487 | 1.06 | 8.3% |
| omp | 3b centers of mass | 0.02756 | 0.02827 | 0.975 | 0.487 | 1.05 | 1.4% |
| omp | 3c BH walk+Z | 0.8511 | 0.8474 | 1 | 0.502 | 0.991 | 41.2% |
| omp | 4 gradient | 0.003073 | 0.002975 | 1.03 | 0.516 | 0.936 | 0.1% |
| omp | per-iteration (2+3a+3b+3c+4) | 1.137 | 1.143 | 0.996 | 0.498 | 1.01 | 55.6% |
| pthreads | 1a bisection | 0.1695 | 0.1626 | 1.04 | 0.521 | 0.919 | 7.8% |
| pthreads | 1b symmetrize | 0.7254 | 0.7732 | 0.938 | 0.469 | 1.13 | 36.9% |
| pthreads | 2 attraction | 0.08887 | 0.09066 | 0.98 | 0.49 | 1.04 | 4.3% |
| pthreads | 3a tree build | 0.2071 | 0.1738 | 1.19 | 0.596 | 0.679 | 8.3% |
| pthreads | 3b centers of mass | 0.03156 | 0.02845 | 1.11 | 0.555 | 0.803 | 1.4% |
| pthreads | 3c BH walk+Z | 0.8463 | 0.8614 | 0.982 | 0.491 | 1.04 | 41.2% |
| pthreads | 4 gradient | 0.002775 | 0.003141 | 0.884 | 0.442 | 1.26 | 0.2% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 1.177 | 1.157 | 1.02 | 0.508 | 0.967 | 55.3% |
| cilk | 1a bisection | 0.1726 | 0.1677 | 1.03 | 0.515 | 0.943 | 8.4% |
| cilk | 1b symmetrize | 0.6951 | 0.7159 | 0.971 | 0.485 | 1.06 | 35.9% |
| cilk | 2 attraction | 0.0903 | 0.09027 | 1 | 0.5 | 0.999 | 4.5% |
| cilk | 3a tree build | 0.2025 | 0.2576 | 0.786 | 0.393 | 1.54 | 12.9% |
| cilk | 3b centers of mass | 0.05604 | 0.054 | 1.04 | 0.519 | 0.927 | 2.7% |
| cilk | 3c BH walk+Z | 0.6788 | 0.7036 | 0.965 | 0.482 | 1.07 | 35.3% |
| cilk | 4 gradient | 0.003803 | 0.003825 | 0.994 | 0.497 | 1.01 | 0.2% |
| cilk | per-iteration (2+3a+3b+3c+4) | 1.031 | 1.109 | 0.93 | 0.465 | 1.15 | 55.7% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 22.4% | 20.4% |
| omp | 1 | 18.6% | 17.1% |
| omp | 2 | 19.1% | 17.5% |
| pthreads | 1 | 22.0% | 20.3% |
| pthreads | 2 | 19.0% | 17.5% |
| cilk | 1 | 27.6% | 25.1% |
| cilk | 2 | 30.7% | 28.1% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 276 | 7.94 | - | - | 371 | 4.56 |
| omp | 1 | 343 | 9.85 | - | - | 371 | 4.24 |
| omp | 2 | 330 | 9.47 | - | - | 371 | 8.45 |
| pthreads | 1 | 343 | 9.85 | - | - | 371 | 4.22 |
| pthreads | 2 | 336 | 9.66 | - | - | 371 | 8.59 |
| cilk | 1 | 338 | 9.69 | - | - | 371 | 3.39 |
| cilk | 2 | 338 | 9.7 | - | - | 371 | 7.02 |


![scaling](plots/scaling_coPapersDBLP.png)
![phases](plots/phases_coPapersDBLP.png)
![breakdown](plots/breakdown_coPapersDBLP.png)

### Graph `com-Amazon`  (n=334863, nnz(W)=1851744, nnz(P)=1851744, degree min/mean/max = 1/5.5/549, perplexity 10, theta 0.5)

Degree skew max/mean = **100x**; unconverged/clamped rows = 334863.

**Total pipeline (steps 1-4), build `gcc`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 0.712 | 1 | 1 | 1 |
| omp | 1 | 0.731 | 1 | 1 | 0.974 |
| omp | 2 | 0.7497 | 0.975 | 0.488 | 0.95 |
| pthreads | 1 | 0.8002 | 1 | 1 | 0.89 |
| pthreads | 2 | 0.707 | 1.13 | 0.566 | 1.01 |
| cilk | 1 | 0.6112 | 1 | 1 | 1.16 |
| cilk | 2 | 0.6696 | 0.913 | 0.456 | 1.06 |


**Per-phase scaling at p=2** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| omp | 1a bisection | 0.0134 | 0.01213 | 1.11 | 0.553 | 0.81 | 1.6% |
| omp | 1b symmetrize | 0.06725 | 0.06876 | 0.978 | 0.489 | 1.05 | 9.2% |
| omp | 2 attraction | 0.01372 | 0.0142 | 0.966 | 0.483 | 1.07 | 1.9% |
| omp | 3a tree build | 0.08636 | 0.08684 | 0.994 | 0.497 | 1.01 | 11.6% |
| omp | 3b centers of mass | 0.01205 | 0.0136 | 0.886 | 0.443 | 1.26 | 1.8% |
| omp | 3c BH walk+Z | 0.5357 | 0.5516 | 0.971 | 0.486 | 1.06 | 73.6% |
| omp | 4 gradient | 0.002471 | 0.002518 | 0.981 | 0.491 | 1.04 | 0.3% |
| omp | per-iteration (2+3a+3b+3c+4) | 0.6503 | 0.6688 | 0.972 | 0.486 | 1.06 | 89.2% |
| pthreads | 1a bisection | 0.01409 | 0.01139 | 1.24 | 0.619 | 0.616 | 1.6% |
| pthreads | 1b symmetrize | 0.08804 | 0.06001 | 1.47 | 0.733 | 0.363 | 8.5% |
| pthreads | 2 attraction | 0.01648 | 0.01173 | 1.41 | 0.703 | 0.423 | 1.7% |
| pthreads | 3a tree build | 0.1063 | 0.07543 | 1.41 | 0.705 | 0.419 | 10.7% |
| pthreads | 3b centers of mass | 0.01416 | 0.01185 | 1.19 | 0.597 | 0.674 | 1.7% |
| pthreads | 3c BH walk+Z | 0.5591 | 0.5347 | 1.05 | 0.523 | 0.913 | 75.6% |
| pthreads | 4 gradient | 0.002091 | 0.001856 | 1.13 | 0.563 | 0.775 | 0.3% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 0.6981 | 0.6356 | 1.1 | 0.549 | 0.821 | 89.9% |
| cilk | 1a bisection | 0.01331 | 0.01509 | 0.882 | 0.441 | 1.27 | 2.3% |
| cilk | 1b symmetrize | 0.05548 | 0.05983 | 0.927 | 0.464 | 1.16 | 8.9% |
| cilk | 2 attraction | 0.01181 | 0.01223 | 0.966 | 0.483 | 1.07 | 1.8% |
| cilk | 3a tree build | 0.08026 | 0.1132 | 0.709 | 0.354 | 1.82 | 16.9% |
| cilk | 3b centers of mass | 0.01912 | 0.01971 | 0.97 | 0.485 | 1.06 | 2.9% |
| cilk | 3c BH walk+Z | 0.4298 | 0.4474 | 0.961 | 0.48 | 1.08 | 66.8% |
| cilk | 4 gradient | 0.0015 | 0.002135 | 0.702 | 0.351 | 1.85 | 0.3% |
| cilk | per-iteration (2+3a+3b+3c+4) | 0.5425 | 0.5947 | 0.912 | 0.456 | 1.19 | 88.8% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 14.8% | 14.5% |
| omp | 1 | 15.5% | 15.1% |
| omp | 2 | 15.4% | 15.0% |
| pthreads | 1 | 17.7% | 17.3% |
| pthreads | 2 | 14.0% | 13.7% |
| cilk | 1 | 18.8% | 18.3% |
| cilk | 2 | 22.9% | 22.4% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 159 | 5.6 | - | - | 360 | 4.4 |
| omp | 1 | 135 | 4.76 | - | - | 360 | 4.45 |
| omp | 2 | 130 | 4.59 | - | - | 360 | 9.15 |
| pthreads | 1 | 112 | 3.96 | - | - | 360 | 4.64 |
| pthreads | 2 | 158 | 5.56 | - | - | 360 | 8.87 |
| cilk | 1 | 157 | 5.53 | - | - | 360 | 3.57 |
| cilk | 2 | 151 | 5.34 | - | - | 360 | 7.42 |


![scaling](plots/scaling_com-Amazon.png)
![phases](plots/phases_com-Amazon.png)
![breakdown](plots/breakdown_com-Amazon.png)

### Graph `k49_norm_10NN`  (n=38547, nnz(W)=618158, nnz(P)=618158, degree min/mean/max = 10/16.0/551, perplexity 10, theta 0.5)

Degree skew max/mean = **34x**; unconverged/clamped rows = 4449.

**Total pipeline (steps 1-4), build `gcc`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the same build (Sseq).

| backend | p | time [s] | S1 | efficiency S1/p | Sseq |
|---|---|---|---|---|---|
| seq | 1 | 0.1284 | 1 | 1 | 1 |
| omp | 1 | 0.1317 | 1 | 1 | 0.975 |
| omp | 2 | 0.1337 | 0.985 | 0.493 | 0.96 |
| pthreads | 1 | 0.1315 | 1 | 1 | 0.976 |
| pthreads | 2 | 0.133 | 0.989 | 0.495 | 0.966 |
| cilk | 1 | 0.1262 | 1 | 1 | 1.02 |
| cilk | 2 | 0.1311 | 0.963 | 0.482 | 0.98 |


**Per-phase scaling at p=2** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); high e or low efficiency marks the bottleneck).

| backend | phase | T(1) [s] | T(p) [s] | S1 | eff | Karp-Flatt e | share of T(p) |
|---|---|---|---|---|---|---|---|
| omp | 1a bisection | 0.06043 | 0.06024 | 1 | 0.502 | 0.994 | 45.1% |
| omp | 1b symmetrize | 0.01706 | 0.01736 | 0.982 | 0.491 | 1.04 | 13.0% |
| omp | 2 attraction | 0.001544 | 0.001608 | 0.96 | 0.48 | 1.08 | 1.2% |
| omp | 3a tree build | 0.004177 | 0.004574 | 0.913 | 0.457 | 1.19 | 3.4% |
| omp | 3b centers of mass | 0.0006483 | 0.0006742 | 0.962 | 0.481 | 1.08 | 0.5% |
| omp | 3c BH walk+Z | 0.04752 | 0.04887 | 0.973 | 0.486 | 1.06 | 36.5% |
| omp | 4 gradient | 0.00035 | 0.0003716 | 0.942 | 0.471 | 1.12 | 0.3% |
| omp | per-iteration (2+3a+3b+3c+4) | 0.05424 | 0.05609 | 0.967 | 0.484 | 1.07 | 42.0% |
| pthreads | 1a bisection | 0.06025 | 0.05881 | 1.02 | 0.512 | 0.952 | 44.2% |
| pthreads | 1b symmetrize | 0.01696 | 0.01792 | 0.946 | 0.473 | 1.11 | 13.5% |
| pthreads | 2 attraction | 0.001597 | 0.001652 | 0.967 | 0.483 | 1.07 | 1.2% |
| pthreads | 3a tree build | 0.004344 | 0.004933 | 0.881 | 0.44 | 1.27 | 3.7% |
| pthreads | 3b centers of mass | 0.000613 | 0.0006997 | 0.876 | 0.438 | 1.28 | 0.5% |
| pthreads | 3c BH walk+Z | 0.04742 | 0.04859 | 0.976 | 0.488 | 1.05 | 36.5% |
| pthreads | 4 gradient | 0.0003205 | 0.0003538 | 0.906 | 0.453 | 1.21 | 0.3% |
| pthreads | per-iteration (2+3a+3b+3c+4) | 0.0543 | 0.05623 | 0.966 | 0.483 | 1.07 | 42.3% |
| cilk | 1a bisection | 0.06062 | 0.06184 | 0.98 | 0.49 | 1.04 | 47.2% |
| cilk | 1b symmetrize | 0.01715 | 0.01903 | 0.901 | 0.451 | 1.22 | 14.5% |
| cilk | 2 attraction | 0.001602 | 0.001613 | 0.993 | 0.496 | 1.01 | 1.2% |
| cilk | 3a tree build | 0.005066 | 0.005667 | 0.894 | 0.447 | 1.24 | 4.3% |
| cilk | 3b centers of mass | 0.0009846 | 0.0009852 | 0.999 | 0.5 | 1 | 0.8% |
| cilk | 3c BH walk+Z | 0.04063 | 0.04142 | 0.981 | 0.49 | 1.04 | 31.6% |
| cilk | 4 gradient | 0.0002036 | 0.0005169 | 0.394 | 0.197 | 4.08 | 0.4% |
| cilk | per-iteration (2+3a+3b+3c+4) | 0.04848 | 0.0502 | 0.966 | 0.483 | 1.07 | 38.3% |


**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):

| backend | p | (3a+3b)/(3a+3b+3c) | (3a+3b)/iteration |
|---|---|---|---|
| seq | 1 | 8.4% | 8.1% |
| omp | 1 | 9.2% | 8.9% |
| omp | 2 | 9.7% | 9.4% |
| pthreads | 1 | 9.5% | 9.1% |
| pthreads | 2 | 10.4% | 10.0% |
| cilk | 1 | 13.0% | 12.5% |
| cilk | 2 | 13.8% | 13.3% |


**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; 'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).

| backend | p | Mnnz(P)/s (step 2) | step-2 GB/s (model) | STREAM GB/s | % of STREAM | nodes/pt (3c) | thread-ns / visit (3c) |
|---|---|---|---|---|---|---|---|
| seq | 1 | 436 | 13.3 | - | - | 278 | 4.41 |
| omp | 1 | 400 | 12.2 | - | - | 278 | 4.44 |
| omp | 2 | 385 | 11.7 | - | - | 278 | 9.13 |
| pthreads | 1 | 387 | 11.8 | - | - | 278 | 4.43 |
| pthreads | 2 | 374 | 11.4 | - | - | 278 | 9.08 |
| cilk | 1 | 386 | 11.8 | - | - | 278 | 3.79 |
| cilk | 2 | 383 | 11.7 | - | - | 278 | 7.74 |


![scaling](plots/scaling_k49_norm_10NN.png)
![phases](plots/phases_k49_norm_10NN.png)
![breakdown](plots/breakdown_k49_norm_10NN.png)

## 3. Crossover: Barnes-Hut (3a+3b+3c) vs direct O(n^2) repulsion

Interpolated crossover n (BH becomes faster than direct; theta=0.5):

| backend | p | crossover n |
|---|---|---|
| seq | 1 | 623 |
| omp | 1 | 645 |
| omp | 2 | 872 |
| pthreads | 1 | 658 |
| pthreads | 2 | 847 |
| cilk | 1 | 688 |
| cilk | 2 | 670 |


| backend | p | n | BH [s] | direct [s] | direct/BH |
|---|---|---|---|---|---|
| seq | 1 | 250 | 0.000153 | 7.902e-05 | 0.516 |
| seq | 1 | 500 | 0.0003764 | 0.0003149 | 0.837 |
| seq | 1 | 1000 | 0.0008683 | 0.001274 | 1.47 |
| seq | 1 | 2000 | 0.00188 | 0.004981 | 2.65 |
| seq | 1 | 4000 | 0.00409 | 0.01992 | 4.87 |
| seq | 1 | 8000 | 0.009203 | 0.08214 | 8.93 |
| seq | 1 | 16000 | 0.02007 | 0.3355 | 16.7 |
| seq | 1 | 32000 | 0.04411 | 1.373 | 31.1 |
| omp | 1 | 250 | 0.0001691 | 7.96e-05 | 0.471 |
| omp | 1 | 500 | 0.0003888 | 0.0003149 | 0.81 |
| omp | 1 | 1000 | 0.0008816 | 0.00127 | 1.44 |
| omp | 1 | 2000 | 0.001899 | 0.004993 | 2.63 |
| omp | 1 | 4000 | 0.004224 | 0.02048 | 4.85 |
| omp | 1 | 8000 | 0.00936 | 0.08179 | 8.74 |
| omp | 1 | 16000 | 0.02035 | 0.344 | 16.9 |
| omp | 1 | 32000 | 0.04273 | 1.311 | 30.7 |
| omp | 2 | 250 | 0.0004219 | 0.0001032 | 0.245 |
| omp | 2 | 500 | 0.0005582 | 0.0003238 | 0.58 |
| omp | 2 | 1000 | 0.001118 | 0.001279 | 1.14 |
| omp | 2 | 2000 | 0.002085 | 0.004994 | 2.4 |
| omp | 2 | 4000 | 0.004528 | 0.02047 | 4.52 |
| omp | 2 | 8000 | 0.01011 | 0.08627 | 8.53 |
| omp | 2 | 16000 | 0.02071 | 0.3294 | 15.9 |
| omp | 2 | 32000 | 0.04284 | 1.304 | 30.4 |
| pthreads | 1 | 250 | 0.0002198 | 9.658e-05 | 0.439 |
| pthreads | 1 | 500 | 0.0003975 | 0.0003146 | 0.792 |
| pthreads | 1 | 1000 | 0.0008891 | 0.00127 | 1.43 |
| pthreads | 1 | 2000 | 0.001895 | 0.005033 | 2.66 |
| pthreads | 1 | 4000 | 0.004157 | 0.02017 | 4.85 |
| pthreads | 1 | 8000 | 0.009505 | 0.09372 | 9.86 |
| pthreads | 1 | 16000 | 0.01992 | 0.3227 | 16.2 |
| pthreads | 1 | 32000 | 0.04311 | 1.299 | 30.1 |
| pthreads | 2 | 250 | 0.0003418 | 8.514e-05 | 0.249 |
| pthreads | 2 | 500 | 0.0005638 | 0.0003361 | 0.596 |
| pthreads | 2 | 1000 | 0.001103 | 0.001299 | 1.18 |
| pthreads | 2 | 2000 | 0.00216 | 0.005065 | 2.35 |
| pthreads | 2 | 4000 | 0.0046 | 0.02043 | 4.44 |
| pthreads | 2 | 8000 | 0.01039 | 0.08832 | 8.5 |
| pthreads | 2 | 16000 | 0.01956 | 0.3131 | 16 |
| pthreads | 2 | 32000 | 0.04386 | 1.301 | 29.7 |
| cilk | 1 | 250 | 0.0001749 | 7.552e-05 | 0.432 |
| cilk | 1 | 500 | 0.0003929 | 0.0002985 | 0.76 |
| cilk | 1 | 1000 | 0.0008692 | 0.001199 | 1.38 |
| cilk | 1 | 2000 | 0.001873 | 0.004819 | 2.57 |
| cilk | 1 | 4000 | 0.004038 | 0.01928 | 4.77 |
| cilk | 1 | 8000 | 0.008516 | 0.07815 | 9.18 |
| cilk | 1 | 16000 | 0.01803 | 0.3029 | 16.8 |
| cilk | 1 | 32000 | 0.03716 | 1.242 | 33.4 |
| cilk | 2 | 250 | 0.0001732 | 7.536e-05 | 0.435 |
| cilk | 2 | 500 | 0.0003841 | 0.000298 | 0.776 |
| cilk | 2 | 1000 | 0.0008554 | 0.001211 | 1.42 |
| cilk | 2 | 2000 | 0.001846 | 0.004974 | 2.69 |
| cilk | 2 | 4000 | 0.00403 | 0.01938 | 4.81 |
| cilk | 2 | 8000 | 0.008935 | 0.07724 | 8.64 |
| cilk | 2 | 16000 | 0.01827 | 0.3044 | 16.7 |
| cilk | 2 | 32000 | 0.04187 | 1.255 | 30 |


![crossover](plots/crossover.png)
