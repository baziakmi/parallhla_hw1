#include <math.h>
#include "io_verify.h"
#include "mem.h"

DiffStats diff_arrays(const real_t *a, const real_t *b, size_t n)
{
    DiffStats d; double num = 0.0, den = 0.0; size_t i;
    d.max_abs = d.max_rel = d.rel_l2 = 0.0; d.worst = 0;
    for (i = 0; i < n; ++i) {
        double x = a[i], y = b[i], e = fabs(x - y), m = fmax(fabs(x), fabs(y));
        if (e > d.max_abs) { d.max_abs = e; d.worst = i; }
        if (m > 0.0 && e / m > d.max_rel) d.max_rel = e / m;
        num += e * e; den += y * y;
    }
    d.rel_l2 = (den > 0.0) ? sqrt(num / den) : sqrt(num);
    return d;
}

double csr_sum(const CSRMatrix *A)
{
    double s = 0.0; eid_t e;
    for (e = 0; e < A->nnz; ++e) s += A->val[e];
    return s;
}

int csr_is_symmetric_exact(const CSRMatrix *A)
{
    CSRMatrix T; int ok = 1; eid_t e; vid_t i;
    if (A->n_rows != A->n_cols) return 0;
    csr_transpose_seq(A, &T);
    for (i = 0; i <= A->n_rows && ok; ++i) if (A->row_ptr[i] != T.row_ptr[i]) ok = 0;
    for (e = 0; e < A->nnz && ok; ++e)
        if (A->col_idx[e] != T.col_idx[e] || A->val[e] != T.val[e]) ok = 0;
    csr_free(&T);
    return ok;
}
