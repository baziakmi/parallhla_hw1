/* stream_triad [threads] [MiB per array]  ->  "STREAM,<threads>,<GB/s>"
 * STREAM-style triad a[i] = b[i] + s*c[i] (24 B moved per element). Gives the machine's attainable memory
 * bandwidth at p threads, the reference for the bandwidth-bound analysis of Step 2 and Step 3c. */
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(int argc, char **argv)
{
    const int p = argc > 1 ? atoi(argv[1]) : 1;
    const size_t mib = argc > 2 ? (size_t)atol(argv[2]) : 256;
    const long n = (long)(mib * 1024 * 1024 / sizeof(double));
    double *a = (double *)malloc((size_t)n * sizeof(double)), *b = (double *)malloc((size_t)n * sizeof(double)), *c = (double *)malloc((size_t)n * sizeof(double));
    double best = 1e30; int rep; long i;
    if (!a || !b || !c) { fprintf(stderr, "out of memory\n"); return 1; }
    omp_set_num_threads(p < 1 ? 1 : p);
    #pragma omp parallel for schedule(static)           /* first touch by the threads that will use the pages */
    for (i = 0; i < n; ++i) { a[i] = 0.0; b[i] = 1.0 + (double)(i & 7); c[i] = 2.0; }
    for (rep = 0; rep < 8; ++rep) {
        const double t0 = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (i = 0; i < n; ++i) a[i] = b[i] + 3.0 * c[i];
        { const double t = omp_get_wtime() - t0; if (t < best) best = t; }
    }
    printf("STREAM,%d,%.3f,%.4f\n", p, 24.0 * (double)n / best / 1e9, a[n / 2]);   /* print a[] so it is not optimised away */
    free(a); free(b); free(c);
    return 0;
}
