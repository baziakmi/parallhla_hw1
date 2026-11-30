#ifndef TSNE_IO_VERIFY_H
#define TSNE_IO_VERIFY_H
#include <stdint.h>
#include <stddef.h>
#include "types.h"
#include "csr.h"

/* ---- io.c : raw little-endian float64 files, P.csr binary ---- */
int  io_read_f64(const char *path, real_t **out, size_t *count);
int  io_write_f64(const char *path, const real_t *a, size_t count);
int  io_read_embedding(const char *path, Embedding *Y);      /* n = filesize / 16 */
void emb_alloc(Embedding *Y, vid_t n);
void emb_free(Embedding *Y);
/* P.csr layout: int32 n_rows, int32 n_cols, int64 nnz, int64 row_ptr[n+1], int32 col[nnz], f64 val[nnz] */
int  io_write_csr(const char *path, const CSRMatrix *A);
int  io_mkdir(const char *path);

/* ---- verify.c ---- */
typedef struct { double max_abs, max_rel, rel_l2; size_t worst; } DiffStats;
DiffStats diff_arrays(const real_t *a, const real_t *b, size_t n);
double    csr_sum(const CSRMatrix *A);
int       csr_is_symmetric_exact(const CSRMatrix *A);        /* 1 if A == A^T bitwise */

/* ---- gen_synth.c : reproducible PRNG + synthetic data ---- */
typedef struct { uint64_t s[4]; } Rng;
void     rng_seed(Rng *r, uint64_t seed);
uint64_t rng_next(Rng *r);
double   rng_unif(Rng *r);       /* [0,1) */
double   rng_normal(Rng *r);     /* N(0,1) */

/* Gaussian clusters in `dim` dimensions, exact brute-force directed kNN (W = Euclidean distances,
 * every row has degree k). Y0 = first 2 coordinates + small noise (non-trivial tree). */
int  gen_clustered_knn(vid_t n, int k, int nclusters, int dim, uint64_t seed,
                       CSRMatrix *W, Embedding *Y0);
/* Heavy-tailed row degrees (Pareto, alpha~1.5, mean ~ 3*dmin) and hub columns; stress for load
 * imbalance. Distances in (0.2, 3.2). Y0 ~ N(0, 2^2). */
int  gen_powerlaw_graph(vid_t n, int dmin, double alpha, uint64_t seed,
                        CSRMatrix *W, Embedding *Y0);
/* Overwrite frac*n random points with exact copies of other points (duplicate stress). */
void gen_embedding_duplicates(Embedding *Y, double frac, uint64_t seed);

#endif
