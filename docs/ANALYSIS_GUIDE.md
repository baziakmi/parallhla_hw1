# Reading the benchmark results: what to check for each bottleneck

Every item is a *hypothesis from the algorithm's structure*, followed by the metric in `report.md` that confirms or refutes it.
Do not copy the hypotheses into the report as findings; copy what the measurements show.

## 0. Methodology (avoid artefacts)
* Use physical cores (turn SMT off or pin `--bind`; `--wrap "numactl --interleave=all"` or `--cpunodebind` for NUMA). Fix the clock if you can.
* `reps` is best-of-N, so the first-touch/page-fault cost of the first repetition is removed (Step 1 allocates inside its timed phases).
* Report speedup both ways: **S1 = T(1)/T(p)** of the same backend (isolates parallel behaviour) and **Sseq = T_seq/T(p)** (what a user gains).
  Different compilers change T(1) (OpenCilk's clang was 0.7-0.8x of gcc in steps 1a and 3c on the dev machine): use the `--same-compiler` rows.
* Karp-Flatt e(p) = (1/S - 1/p)/(1 - 1/p). Constant e => genuine serial fraction (Amdahl). e growing with p => parallel overhead
  (synchronisation, load imbalance, memory contention).

## 1. Step 1a - bisection (compute-bound, degree-skewed)
Cost ~ sum over *reachable* rows of deg_i x iterations_i (one exp per element per iteration). On the course data this step is small:
the pattern-only graphs (com-Amazon, coPapersDBLP) have uniform rows (beta = 0, no iterations) and k49 skips its 4449 degree-10 rows
(see `docs/DATA_CONVENTIONS.md`); sequentially 1a is 2-8% of the time on the pattern graphs and 46% on k49 (distance-weighted).
Check: `sched` table (column 1a) for k49 and synthetic power-law graphs; `unconverged` = rows with unreachable target.
Do NOT assume the "every row runs 200 iterations" stress case: it only exists for synthetic pattern graphs run with the generic kernel.

## 2. Step 1b - transpose + symmetrize (irregular, bandwidth + serial pieces)
On coPapersDBLP this is **38% of the sequential time** (30.5M entries), as large as the BH walk, so its scaling decides the overall speedup there.
Scatter writes into A^T are random; the per-block histograms cost p x n_cols x 4 B; allocation and `csr_alloc` zeroing are serial.
Check: Karp-Flatt e for 1b; if e grows with p, suspect memory contention or the O(n) serial scan/alloc. In-degree hubs (power-law) concentrate the work in a few columns.

## 3. Step 2 - attraction (memory-bandwidth bound)
Arithmetic intensity is about 10 flop per 28 B, far below the machine balance. Check the *bandwidth table*: `step-2 GB/s (model)`
vs `STREAM GB/s` at the same p. The model assumes every y_j gather misses cache, so it is an upper bound; if it approaches 60-80% of
STREAM the step is saturated and S(p) ~ STREAM(p)/STREAM(1) regardless of core count. Neighbour locality (k-NN graphs ordered by
class) makes the gather cache-friendly; a random vertex order makes it worse.

## 4. Steps 3a/3b - tree build and centers of mass (latency, barriers, serial parts)
Work is O(n log n) but the critical path contains: root bounding box, big-node partitions at the top levels, node reservation and
level bookkeeping by one thread, and ~6 barriers per level (omp/pthreads) vs spawn/sync (cilk). Check: `tree-build overhead` table.
It was ~7% of an iteration sequentially; because it scales worse than the walk, its share grows with p. Compare backends in 3a:
level-synchronous (omp, pthreads) vs recursive spawn (cilk); the `pthreads` table (spin vs blocking, mutex vs atomics) isolates barrier cost.
Vary `--qt-big` (cooperative-partition threshold) to see the top-level serial effect.

## 5. Step 3c - BH walk (compute/latency, cache-reuse)
Per-point cost ~ nodes visited (about 180-240 per point at theta=0.5 here). Iterating in tree order makes neighbouring walks share
cache lines. Check `thread-ns / visit` vs p: flat => compute-bound and scalable; rising => cache/bandwidth contention (the
64 B node array exceeds the cache). Check `nodes/pt` against theta and n (grows ~ log n).

## 6. Crossover n (BH vs direct)
Direct is 2n^2 pair evaluations and parallelises almost perfectly; BH is ~ n log n but has serial and synchronisation overhead.
Hypothesis: the crossover n **increases with p** (observed already between p=1 and p=2 on one core) because BH's overhead does not scale.
Report n_cross(p) for each backend from the `crossover` table, and repeat for several theta. The k49_norm_10NN run uses principal submatrices
(`--xo-graph`) because the repulsion cost depends only on the points, not on the graph; Y0 is random Gaussian (what t-SNE starts from).

## 7. Load balance, NUMA, scheduling overheads
* `sched` sweep: static vs dynamic vs guided, chunk 16/64/256. Small chunks balance better but pay dispenser cost (mutex vs atomics in `pthreads`).
* NUMA: arrays allocated or zeroed serially land on the master's node. Compare runs with and without `--wrap "numactl --interleave=all"`.
* Cilk: the worker count is fixed at process start (`CILK_NWORKERS`); the harness sets it per run.

## 8. Suggested structure of the written analysis
1. Setup (machine, compilers, graphs, theta, perplexity) 2. Correctness (bitwise equality across backends, tools/check_backend.sh)
3. Sequential profile (phase shares) 4. Scaling per phase and why (items 1-5 above) 5. Load imbalance 6. Crossover 7. Limits/threats to validity.
