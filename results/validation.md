# Validation against the course reference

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
