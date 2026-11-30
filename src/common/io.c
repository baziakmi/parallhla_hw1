#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <sys/stat.h>
#include "ext.h"
#include "io_verify.h"
#include "mem.h"

/* All binary files are raw little-endian (x86/ARM Linux native). */

int io_read_f64(const char *path, real_t **out, size_t *count)
{
    FILE *f = fopen(path, "rb");
    long sz;
    size_t cnt;
    real_t *a;
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    fseek(f, 0, SEEK_END); sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < 0 || sz % (long)sizeof(real_t)) { fprintf(stderr, "%s: size not a multiple of 8\n", path); fclose(f); return 2; }
    cnt = (size_t)sz / sizeof(real_t);
    a = (real_t *)xmalloc(cnt * sizeof(real_t));
    if (fread(a, sizeof(real_t), cnt, f) != cnt) { fprintf(stderr, "%s: short read\n", path); xfree(a); fclose(f); return 3; }
    fclose(f);
    *out = a; *count = cnt;
    return 0;
}

int io_write_f64(const char *path, const real_t *a, size_t count)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return 1; }
    if (fwrite(a, sizeof(real_t), count, f) != count) { fprintf(stderr, "%s: short write\n", path); fclose(f); return 2; }
    fclose(f);
    return 0;
}

void emb_alloc(Embedding *Y, vid_t n) { Y->n = n; Y->xy = (real_t *)xcalloc(2 * (size_t)n * sizeof(real_t)); }
void emb_free(Embedding *Y) { xfree(Y->xy); Y->xy = NULL; Y->n = 0; }

int io_read_embedding(const char *path, Embedding *Y)
{
    real_t *a; size_t cnt;
    if (io_read_f64(path, &a, &cnt)) return 1;
    if (cnt % 2) { fprintf(stderr, "%s: odd number of doubles\n", path); xfree(a); return 2; }
    Y->n = (vid_t)(cnt / 2); Y->xy = a;
    return 0;
}

int io_write_csr(const char *path, const CSRMatrix *A)
{
    FILE *f = fopen(path, "wb");
    int32_t hdr[2]; int64_t nnz = (int64_t)A->nnz;
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return 1; }
    hdr[0] = A->n_rows; hdr[1] = A->n_cols;
    fwrite(hdr, sizeof(int32_t), 2, f);
    fwrite(&nnz, sizeof(int64_t), 1, f);
    fwrite(A->row_ptr, sizeof(eid_t), (size_t)A->n_rows + 1, f);
    fwrite(A->col_idx, sizeof(vid_t), (size_t)A->nnz, f);
    fwrite(A->val, sizeof(real_t), (size_t)A->nnz, f);
    fclose(f);
    return 0;
}

int csr_read_bin(const char *path, CSRMatrix *A)
{
    FILE *f = fopen(path, "rb");
    int32_t hdr[2]; int64_t nnz;
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    if (fread(hdr, sizeof(int32_t), 2, f) != 2 || fread(&nnz, sizeof(int64_t), 1, f) != 1 || hdr[0] <= 0 || nnz < 0) {
        fprintf(stderr, "%s: bad header\n", path); fclose(f); return 2;
    }
    csr_alloc(A, hdr[0], hdr[1], (eid_t)nnz);
    if (fread(A->row_ptr, sizeof(eid_t), (size_t)hdr[0] + 1, f) != (size_t)hdr[0] + 1 ||
        fread(A->col_idx, sizeof(vid_t), (size_t)nnz, f) != (size_t)nnz ||
        fread(A->val, sizeof(real_t), (size_t)nnz, f) != (size_t)nnz) {
        fprintf(stderr, "%s: truncated\n", path); fclose(f); csr_free(A); return 3;
    }
    fclose(f);
    return 0;
}

int io_mkdir(const char *path)
{
    if (mkdir(path, 0777) != 0 && errno != EEXIST) { fprintf(stderr, "mkdir %s failed\n", path); return 1; }
    return 0;
}

/* ---------------- Matrix Market ---------------- */
typedef struct { real_t val; vid_t col; } Ent;
static int cmp_ent(const void *a, const void *b)
{
    vid_t x = ((const Ent *)a)->col, y = ((const Ent *)b)->col;
    return (x > y) - (x < y);
}
static void lower(char *s) { for (; *s; ++s) *s = (char)tolower((unsigned char)*s); }

int csr_read_mtx(const char *path, CSRMatrix *A)
{
    FILE *f = fopen(path, "r");
    char line[2048], obj[32], fmt[32], field[32], sym[32];
    int pattern, symmetric;
    long nr, nc, ne, k;
    size_t cap, m = 0, e;
    vid_t *ri, *ci;
    real_t *vv;
    eid_t *rp, *nxt, *newrp, w;
    Ent *ents;
    vid_t i;

    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    if (!fgets(line, sizeof line, f) ||
        sscanf(line, "%%%%MatrixMarket %31s %31s %31s %31s", obj, fmt, field, sym) != 4) {
        fprintf(stderr, "%s: bad MatrixMarket banner\n", path); fclose(f); return 2;
    }
    lower(obj); lower(fmt); lower(field); lower(sym);
    if (strcmp(obj, "matrix") || strcmp(fmt, "coordinate") ||
        !(strcmp(field, "real") == 0 || strcmp(field, "integer") == 0 || strcmp(field, "pattern") == 0) ||
        !(strcmp(sym, "general") == 0 || strcmp(sym, "symmetric") == 0)) {
        fprintf(stderr, "%s: unsupported MatrixMarket type (%s %s %s %s)\n", path, obj, fmt, field, sym);
        fclose(f); return 3;
    }
    pattern = (strcmp(field, "pattern") == 0);
    symmetric = (strcmp(sym, "symmetric") == 0);
    do { if (!fgets(line, sizeof line, f)) { fclose(f); return 4; } } while (line[0] == '%');
    if (sscanf(line, "%ld %ld %ld", &nr, &nc, &ne) != 3 || nr != nc || nr <= 0 || ne < 0) {
        fprintf(stderr, "%s: need a square matrix with a valid size line\n", path); fclose(f); return 5;
    }
    cap = (size_t)ne * (symmetric ? 2u : 1u);
    ri = (vid_t *)malloc(cap * sizeof(vid_t) + 1);
    ci = (vid_t *)malloc(cap * sizeof(vid_t) + 1);
    vv = (real_t *)malloc(cap * sizeof(real_t) + 1);
    if (!ri || !ci || !vv) { fprintf(stderr, "out of memory reading %s\n", path); abort(); }

    for (k = 0; k < ne; ++k) {
        char *p; long a, b; double v = 1.0;
        do { if (!fgets(line, sizeof line, f)) { fprintf(stderr, "%s: truncated\n", path); fclose(f); return 6; } }
        while (line[0] == '%' || line[0] == '\n' || line[0] == '\r');
        a = strtol(line, &p, 10); b = strtol(p, &p, 10);
        if (!pattern) v = strtod(p, &p);
        if (a < 1 || a > nr || b < 1 || b > nc) { fprintf(stderr, "%s: index out of range\n", path); fclose(f); return 7; }
        --a; --b;
        if (a == b) continue;                       /* drop self loops */
        ri[m] = (vid_t)a; ci[m] = (vid_t)b; vv[m] = v; ++m;
        if (symmetric) { ri[m] = (vid_t)b; ci[m] = (vid_t)a; vv[m] = v; ++m; }
    }
    fclose(f);

    rp = (eid_t *)calloc((size_t)nr + 1, sizeof(eid_t));
    for (e = 0; e < m; ++e) rp[ri[e] + 1]++;
    for (i = 0; i < (vid_t)nr; ++i) rp[i + 1] += rp[i];
    nxt = (eid_t *)malloc(((size_t)nr + 1) * sizeof(eid_t));
    memcpy(nxt, rp, ((size_t)nr + 1) * sizeof(eid_t));
    ents = (Ent *)malloc(m * sizeof(Ent) + 1);
    for (e = 0; e < m; ++e) { eid_t pos = nxt[ri[e]]++; ents[pos].val = vv[e]; ents[pos].col = ci[e]; }
    free(ri); free(ci); free(vv); free(nxt);

    newrp = (eid_t *)calloc((size_t)nr + 1, sizeof(eid_t));
    w = 0;
    for (i = 0; i < (vid_t)nr; ++i) {
        eid_t s = rp[i], t = rp[i + 1], q;
        vid_t last = -1;
        qsort(ents + s, (size_t)(t - s), sizeof(Ent), cmp_ent);
        for (q = s; q < t; ++q)
            if (ents[q].col != last) { last = ents[q].col; ents[w++] = ents[q]; }
        newrp[i + 1] = w;
    }
    csr_alloc(A, (vid_t)nr, (vid_t)nc, w);
    memcpy(A->row_ptr, newrp, ((size_t)nr + 1) * sizeof(eid_t));
    for (e = 0; e < (size_t)w; ++e) { A->col_idx[e] = ents[e].col; A->val[e] = ents[e].val; }
    free(ents); free(rp); free(newrp);
    return 0;
}

int csr_write_mtx(const char *path, const CSRMatrix *A)
{
    FILE *f = fopen(path, "w");
    vid_t i; eid_t e;
    if (!f) { fprintf(stderr, "cannot write %s\n", path); return 1; }
    fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n%d %d %lld\n",
            (int)A->n_rows, (int)A->n_cols, (long long)A->nnz);
    for (i = 0; i < A->n_rows; ++i)
        for (e = A->row_ptr[i]; e < A->row_ptr[i + 1]; ++e)
            fprintf(f, "%d %d %.17g\n", (int)i + 1, (int)A->col_idx[e] + 1, A->val[e]);
    fclose(f);
    return 0;
}
