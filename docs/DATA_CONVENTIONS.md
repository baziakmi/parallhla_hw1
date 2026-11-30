# The course datasets (.mat): conventions and validation

Each dataset NAME comes as three MATLAB v7.3 (HDF5) files; `tools/mat2tsne.py` converts them to `data/NAME/`.

| file | contents | used as |
|---|---|---|
| `NAME.mat` | sparse `A` (CSC: `jc`,`ir`,`data`), `label` | graph W (symmetric, no diagonal) |
| `NAME-Y0.mat` | `Y0` (n x 2), `u` = 10 (perplexity), `theta` = 0.5 | initial embedding; parameters of the benchmark run |
| `NAME-ref.mat` | `beta`, `Fattr`, `Frep`, `Z`, `theta` = **0.1** | reference results |

## Conventions (each verified against the reference, not assumed)
1. **`A` holds similarities** `w_ij` in (0,1]: `p(j|i) ~ w_ij^beta_i = exp(-beta_i * d_ij^2)` with `d^2 = -ln(w)`. Evidence: on
   `k49_norm_10NN`, the perplexity computed from `d^2 = -ln w` with the reference beta is 10.0000 for every row (all other candidate
   transforms give 1-550). `mat2tsne.py` therefore stores `val = -ln(w)` and the tools run with `--w-is-sqdist`.
2. **beta = 0 (uniform p) when the target perplexity is unreachable**: rows with degree <= u (4449 rows of k49, 305047 of com-Amazon,
   107966 of coPapersDBLP) and rows whose weights are all equal (every row of the pattern-only graphs). `include/kernels_ext.h`
   (`perplexity_row_ref`) implements this and delegates every other row to your unchanged `perplexity_row`.
   Consequence: **Step 1a is almost free on com-Amazon / coPapersDBLP** (no bisection iterations run).
3. Entropy in nats; `P = (Pc + Pc^T)/(2n)`; `F_attr = sum_j p_ij q_ij Z (y_i - y_j)`; `F_rep = (1/Z) sum_j q_ij^2 Z^2 ...` as in the spec:
   with the reference beta, F_attr is reproduced to **7e-16** relative error.
4. **Two thetas**: the Y0 files say 0.5 (use for benchmarking), the reference was computed with 0.1 (use for validation).
5. `Y0[i,:] = (x_i, y_i)`; Y0 is not a tiny Gaussian (std ~ 2-4), so the quadtree is realistic.

## Validation (`tools/bench.py validate`, theta = 0.1; identical numbers for seq/omp/pthreads/cilk)
| dataset | beta | F_attr | F_rep (BH) | Z (BH) |
|---|---|---|---|---|
| k49_norm_10NN | 3.3e-7 (34095 of 34098 beta>0 rows bitwise equal; 3 rows stop one bisection step apart) | 4.5e-7 | 4.0e-4 | 3.0e-4 |
| com-Amazon | **0 (bitwise)** | **0 (bitwise)** | 2.3e-4 | 2.1e-4 |
| coPapersDBLP | **0 (bitwise)** | **0 (bitwise)** | 1.7e-4 | 1.6e-4 |

Steps 1 and 2 reproduce the reference exactly (up to the bisection stopping rule). **F_rep and Z agree to ~2-4e-4, not to roundoff**:
the reference is a Barnes-Hut result of a slightly different (more conservative) variant. For k49 the exact O(n^2) sum is 1.5e-4 from the
reference (Z: 8.7e-5) while our BH at the same theta is 5.3e-4 from the exact sum, so the gap is the BH approximation, not a bug.
Variants tried (none reproduces the reference to roundoff): square-root-cell tree with s = side / half-side / diagonal, distance to cell centre /
centre of mass / Chebyshev, tight point bounding boxes, nearest cell edge; bounding-rectangle tree with s = max(w,h), half, diagonal, w, sqrt(wh), min.
The closest (s = cell diagonal) is still 1.2e-4 from the reference. If exact agreement is required, ask for the reference's opening criterion and tree definition;
otherwise a tolerance of ~1e-3 at theta = 0.1 is justified.

## Cross-backend identity on the real data (`tools/check_dataset.sh NAME BACKEND "THREADS"`)
omp, pthreads and cilk are **bitwise identical to seq** (beta, P, F_attr, F_rep, Z, gradient and the byte-exact tree) on all three datasets
(k49: p = 1,3,8 at theta 0.5 and 0.1; com-Amazon and coPapersDBLP: p = 4).
