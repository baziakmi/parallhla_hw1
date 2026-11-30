#include <stdio.h>
#include <string.h>
#include "ext.h"
#include "csr.h"
#include "mem.h"

void csr_alloc(CSRMatrix *A, vid_t nr, vid_t nc, eid_t nnz)
{
    A->n_rows = nr; A->n_cols = nc; A->nnz = nnz;
    A->row_ptr = (eid_t *)xcalloc(((size_t)nr + 1) * sizeof(eid_t));
    A->col_idx = (vid_t *)xmalloc((size_t)nnz * sizeof(vid_t));
    A->val     = (real_t *)xmalloc((size_t)nnz * sizeof(real_t));
}

void csr_resize_nnz(CSRMatrix *A, eid_t nnz)
{
    xfree(A->col_idx); xfree(A->val);
    A->nnz = nnz;
    A->col_idx = (vid_t *)xmalloc((size_t)nnz * sizeof(vid_t));
    A->val     = (real_t *)xmalloc((size_t)nnz * sizeof(real_t));
}

void csr_free(CSRMatrix *A)
{
    xfree(A->row_ptr); xfree(A->col_idx); xfree(A->val);
    memset(A, 0, sizeof *A);
}

int csr_validate(const CSRMatrix *A)
{
    vid_t i;
    eid_t e;
    if (A->row_ptr[0] != 0 || A->row_ptr[A->n_rows] != A->nnz) { fprintf(stderr, "csr: bad row_ptr ends\n"); return 1; }
    for (i = 0; i < A->n_rows; ++i) {
        if (A->row_ptr[i + 1] < A->row_ptr[i]) { fprintf(stderr, "csr: row_ptr not monotone at %d\n", (int)i); return 2; }
        for (e = A->row_ptr[i]; e < A->row_ptr[i + 1]; ++e) {
            if (A->col_idx[e] < 0 || A->col_idx[e] >= A->n_cols) { fprintf(stderr, "csr: col out of range row %d\n", (int)i); return 3; }
            if (e > A->row_ptr[i] && A->col_idx[e] <= A->col_idx[e - 1]) { fprintf(stderr, "csr: row %d not strictly ascending\n", (int)i); return 4; }
        }
    }
    return 0;
}

void csr_row_degree_stats(const CSRMatrix *A, vid_t *min_d, vid_t *max_d, double *mean_d)
{
    vid_t i, mn = 0x7fffffff, mx = 0;
    for (i = 0; i < A->n_rows; ++i) {
        vid_t d = (vid_t)(A->row_ptr[i + 1] - A->row_ptr[i]);
        if (d < mn) mn = d;
        if (d > mx) mx = d;
    }
    if (A->n_rows == 0) mn = 0;
    *min_d = mn; *max_d = mx;
    *mean_d = A->n_rows ? (double)A->nnz / (double)A->n_rows : 0.0;
}

void csr_transpose_seq(const CSRMatrix *A, CSRMatrix *AT)
{
    vid_t i, j;
    eid_t e, *next;
    csr_alloc(AT, A->n_cols, A->n_rows, A->nnz);
    for (e = 0; e < A->nnz; ++e) AT->row_ptr[A->col_idx[e] + 1]++;
    for (j = 0; j < A->n_cols; ++j) AT->row_ptr[j + 1] += AT->row_ptr[j];
    next = (eid_t *)xmalloc(((size_t)A->n_cols + 1) * sizeof(eid_t));
    memcpy(next, AT->row_ptr, ((size_t)A->n_cols + 1) * sizeof(eid_t));
    for (i = 0; i < A->n_rows; ++i)
        for (e = A->row_ptr[i]; e < A->row_ptr[i + 1]; ++e) {
            eid_t pos = next[A->col_idx[e]]++;
            AT->col_idx[pos] = i;
            AT->val[pos] = A->val[e];
        }
    xfree(next);
}
