#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "io_verify.h"
#include "mem.h"

/* ---- xoshiro256** seeded by splitmix64: identical streams on every compiler/libc ---- */
static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

void rng_seed(Rng *r, uint64_t seed)
{
    int i;
    for (i = 0; i < 4; ++i) r->s[i] = splitmix64(&seed);
}
uint64_t rng_next(Rng *r)
{
    const uint64_t res = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl64(r->s[3], 45);
    return res;
}
double rng_unif(Rng *r) { return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0); }
double rng_normal(Rng *r)
{
    const double u1 = 1.0 - rng_unif(r), u2 = rng_unif(r);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

int gen_clustered_knn(vid_t n, int k, int nclusters, int dim, uint64_t seed,
                      CSRMatrix *W, Embedding *Y0)
{
    Rng r; double *X, *ctr, *sd; double *bd; vid_t *bi; vid_t i, j; int c, d;
    if (n < 3 || k < 1 || k > n - 1 || dim < 2 || nclusters < 1) return 1;
    rng_seed(&r, seed);
    X   = (double *)malloc((size_t)n * (size_t)dim * sizeof(double));
    ctr = (double *)malloc((size_t)nclusters * (size_t)dim * sizeof(double));
    sd  = (double *)malloc((size_t)nclusters * sizeof(double));
    for (c = 0; c < nclusters; ++c) {
        for (d = 0; d < dim; ++d) ctr[c * dim + d] = 8.0 * rng_unif(&r);
        sd[c] = 0.5 + rng_unif(&r);                      /* varying density */
    }
    emb_alloc(Y0, n);
    for (i = 0; i < n; ++i) {
        c = (int)(rng_unif(&r) * nclusters); if (c >= nclusters) c = nclusters - 1;
        for (d = 0; d < dim; ++d) X[(size_t)i * dim + d] = ctr[c * dim + d] + sd[c] * rng_normal(&r);
        Y0->xy[2 * (size_t)i]     = X[(size_t)i * dim]     + 0.05 * rng_normal(&r);
        Y0->xy[2 * (size_t)i + 1] = X[(size_t)i * dim + 1] + 0.05 * rng_normal(&r);
    }
    csr_alloc(W, n, n, (eid_t)n * k);
    bd = (double *)malloc((size_t)k * sizeof(double));
    bi = (vid_t *)malloc((size_t)k * sizeof(vid_t));
    for (i = 0; i < n; ++i) {
        int cnt = 0, a, b;
        const double *xi = &X[(size_t)i * dim];
        for (j = 0; j < n; ++j) {
            double d2 = 0.0; int pos;
            const double *xj = &X[(size_t)j * dim];
            if (j == i) continue;
            for (d = 0; d < dim; ++d) { double t = xi[d] - xj[d]; d2 += t * t; }
            if (cnt == k && d2 >= bd[k - 1]) continue;
            pos = (cnt < k) ? cnt++ : k - 1;
            while (pos > 0 && bd[pos - 1] > d2) { bd[pos] = bd[pos - 1]; bi[pos] = bi[pos - 1]; --pos; }
            bd[pos] = d2; bi[pos] = j;
        }
        for (a = 1; a < k; ++a) {                        /* sort the k neighbours by column id */
            double dv = bd[a]; vid_t iv = bi[a];
            b = a - 1;
            while (b >= 0 && bi[b] > iv) { bd[b + 1] = bd[b]; bi[b + 1] = bi[b]; --b; }
            bd[b + 1] = dv; bi[b + 1] = iv;
        }
        W->row_ptr[i + 1] = (eid_t)(i + 1) * k;
        for (a = 0; a < k; ++a) {
            W->col_idx[(size_t)i * k + a] = bi[a];
            W->val[(size_t)i * k + a] = sqrt(bd[a]);
        }
    }
    free(X); free(ctr); free(sd); free(bd); free(bi);
    return 0;
}

static int cmp_vid(const void *a, const void *b)
{
    vid_t x = *(const vid_t *)a, y = *(const vid_t *)b;
    return (x > y) - (x < y);
}

int gen_powerlaw_graph(vid_t n, int dmin, double alpha, uint64_t seed, CSRMatrix *W, Embedding *Y0)
{
    Rng r; vid_t i, dcap; vid_t *tmp; vid_t *cols; real_t *vals; eid_t cap, nnz = 0; eid_t *rp;
    if (n < 4 || dmin < 1 || alpha <= 0.0) return 1;
    rng_seed(&r, seed);
    dcap = n / 2; if (dcap < 1) dcap = 1;
    tmp = (vid_t *)malloc((size_t)(dcap + 2) * sizeof(vid_t));
    cap = (eid_t)n * (3 * dmin + 4);
    cols = (vid_t *)malloc((size_t)cap * sizeof(vid_t));
    vals = (real_t *)malloc((size_t)cap * sizeof(real_t));
    rp = (eid_t *)calloc((size_t)n + 1, sizeof(eid_t));
    for (i = 0; i < n; ++i) {
        double u = rng_unif(&r);
        double dd = floor((double)dmin * pow(1.0 - u, -1.0 / alpha));
        vid_t d = (dd > (double)dcap) ? dcap : (vid_t)dd, t, m = 0, cnt = 0;
        tmp[m++] = (i + 1) % n; tmp[m++] = (i + n - 1) % n;   /* ring => min degree 2, connected */
        for (t = 0; t < d; ++t) {
            double a = rng_unif(&r), b = rng_unif(&r);
            vid_t j = (vid_t)((double)n * a * b);             /* hub bias towards low ids */
            if (j >= n) j = n - 1;
            if (j != i) tmp[m++] = j;
        }
        qsort(tmp, (size_t)m, sizeof(vid_t), cmp_vid);
        if (nnz + m > cap) {
            cap = 2 * cap + m;
            cols = (vid_t *)realloc(cols, (size_t)cap * sizeof(vid_t));
            vals = (real_t *)realloc(vals, (size_t)cap * sizeof(real_t));
        }
        for (t = 0; t < m; ++t)
            if (t == 0 || tmp[t] != tmp[t - 1]) { cols[nnz] = tmp[t]; vals[nnz] = 0.2 + 3.0 * rng_unif(&r); ++nnz; ++cnt; }
        (void)cnt;
        rp[i + 1] = nnz;
    }
    csr_alloc(W, n, n, nnz);
    memcpy(W->row_ptr, rp, ((size_t)n + 1) * sizeof(eid_t));
    memcpy(W->col_idx, cols, (size_t)nnz * sizeof(vid_t));
    memcpy(W->val, vals, (size_t)nnz * sizeof(real_t));
    free(tmp); free(cols); free(vals); free(rp);
    emb_alloc(Y0, n);
    for (i = 0; i < 2 * n; ++i) Y0->xy[i] = 2.0 * rng_normal(&r);
    return 0;
}

void gen_embedding_duplicates(Embedding *Y, double frac, uint64_t seed)
{
    Rng r; vid_t t, m = (vid_t)(frac * (double)Y->n);
    rng_seed(&r, seed);
    for (t = 0; t < m; ++t) {
        vid_t i = (vid_t)(rng_next(&r) % (uint64_t)Y->n), j = (vid_t)(rng_next(&r) % (uint64_t)Y->n);
        Y->xy[2 * (size_t)i] = Y->xy[2 * (size_t)j];
        Y->xy[2 * (size_t)i + 1] = Y->xy[2 * (size_t)j + 1];
    }
}
