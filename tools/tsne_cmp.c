/* tsne_cmp DIR_A DIR_B [--rtol 1e-9] [--atol 1e-12]
 * Compares every export file present in both dirs. Pass: |a-b| <= atol + rtol*max(|a|,|b|). Exit 0 = all pass. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static unsigned char *slurp(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb"); long sz; unsigned char *b;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); sz = ftell(f); fseek(f, 0, SEEK_SET);
    b = (unsigned char *)malloc((size_t)sz + 1);
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(b); return NULL; }
    fclose(f); *len = (size_t)sz; return b;
}

static int cmp_f64(const double *a, const double *b, size_t n, double rtol, double atol, const char *name)
{
    size_t i, bad = 0; double mabs = 0, mrel = 0;
    for (i = 0; i < n; ++i) {
        double e = fabs(a[i] - b[i]), m = fmax(fabs(a[i]), fabs(b[i]));
        if (!(e <= atol + rtol * m)) ++bad;           /* also catches NaN */
        if (e > mabs) mabs = e;
        if (m > 0 && e / m > mrel) mrel = e / m;
    }
    printf("  %-18s n=%-9zu max_abs=%.3e max_rel=%.3e  %s\n", name, n, mabs, mrel, bad ? "FAIL" : "ok");
    return bad != 0;
}

int main(int argc, char **argv)
{
    static const char *names[] = { "beta.f64", "fattr.f64", "frep.f64", "z.f64", "grad.f64",
                                   "frep_direct.f64", "z_direct.f64", "grad_direct.f64", "P.csr", "tree.bin" };
    double rtol = 1e-9, atol = 1e-12; int a, k, fails = 0, compared = 0;
    if (argc < 3) { fprintf(stderr, "usage: %s DIR_A DIR_B [--rtol x] [--atol x]\n", argv[0]); return 2; }
    for (a = 3; a + 1 < argc; a += 2) {
        if (!strcmp(argv[a], "--rtol")) rtol = atof(argv[a + 1]);
        else if (!strcmp(argv[a], "--atol")) atol = atof(argv[a + 1]);
    }
    printf("comparing %s vs %s (rtol=%g atol=%g)\n", argv[1], argv[2], rtol, atol);
    for (k = 0; k < (int)(sizeof names / sizeof *names); ++k) {
        char pa[1024], pb[1024]; size_t la, lb;
        unsigned char *A, *B;
        snprintf(pa, sizeof pa, "%s/%s", argv[1], names[k]);
        snprintf(pb, sizeof pb, "%s/%s", argv[2], names[k]);
        A = slurp(pa, &la); B = slurp(pb, &lb);
        if (!A && !B) continue;
        if (!A || !B || la != lb) { printf("  %-18s MISSING or size mismatch\n", names[k]); ++fails; free(A); free(B); continue; }
        ++compared;
        if (strcmp(names[k], "tree.bin") == 0) {
            if (memcmp(A, B, la) != 0) { printf("  %-18s tree (ids/bounds/COM/permutation) differs  FAIL\n", names[k]); ++fails; }
            else printf("  %-18s %zu bytes byte-identical (node ids, level_start, COM, permutation)  ok\n", names[k], la);
        } else if (strcmp(names[k], "P.csr") == 0) {
            int32_t nr; int64_t nnz; size_t off = 8 + 8, rp, ci;
            memcpy(&nr, A, 4); memcpy(&nnz, A + 8, 8);
            rp = (size_t)(nr + 1) * 8; ci = (size_t)nnz * 4;
            if (memcmp(A, B, off + rp + ci) != 0) { printf("  %-18s structure (row_ptr/col) differs  FAIL\n", names[k]); ++fails; }
            else {
                double *va = (double *)malloc((size_t)nnz * 8 + 8), *vb = (double *)malloc((size_t)nnz * 8 + 8);
                memcpy(va, A + off + rp + ci, (size_t)nnz * 8);       /* memcpy: offset may be unaligned */
                memcpy(vb, B + off + rp + ci, (size_t)nnz * 8);
                fails += cmp_f64(va, vb, (size_t)nnz, rtol, atol, "P.csr values");
                free(va); free(vb);
            }
        } else {
            fails += cmp_f64((const double *)(void *)A, (const double *)(void *)B, la / 8, rtol, atol, names[k]);
        }
        free(A); free(B);
    }
    printf("%s (%d files compared)\n", fails ? "MISMATCH" : "MATCH", compared);
    return fails != 0;
}
