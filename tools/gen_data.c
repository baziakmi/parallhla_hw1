/* tsne_gen knn|powerlaw n k seed prefix [dup_frac]   ->  prefix.mtx, prefix_y0.f64 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ext.h"
#include "io_verify.h"

int main(int argc, char **argv)
{
    CSRMatrix W; Embedding Y; char path[1024];
    int n, k, rc; unsigned long long seed; double dup = 0.0;
    if (argc < 6) {
        fprintf(stderr, "usage: %s knn|powerlaw n k seed prefix [dup_frac]\n"
                        "  knn: k nearest neighbours of 8-D Gaussian clusters; powerlaw: k = dmin of Pareto degrees\n", argv[0]);
        return 2;
    }
    n = atoi(argv[2]); k = atoi(argv[3]); seed = strtoull(argv[4], NULL, 10);
    if (argc > 6) dup = atof(argv[6]);
    if (strcmp(argv[1], "knn") == 0)           rc = gen_clustered_knn(n, k, n / 500 + 6, 8, seed, &W, &Y);
    else if (strcmp(argv[1], "powerlaw") == 0) rc = gen_powerlaw_graph(n, k, 1.5, seed, &W, &Y);
    else rc = 1;
    if (rc) { fprintf(stderr, "generation failed (check n,k)\n"); return 1; }
    if (dup > 0.0) gen_embedding_duplicates(&Y, dup, seed + 7);
    snprintf(path, sizeof path, "%s.mtx", argv[5]);          if (csr_write_mtx(path, &W)) return 1;
    snprintf(path, sizeof path, "%s_y0.f64", argv[5]);       if (io_write_f64(path, Y.xy, 2 * (size_t)Y.n)) return 1;
    printf("wrote %s.mtx (n=%d nnz=%lld) and %s_y0.f64\n", argv[5], n, (long long)W.nnz, argv[5]);
    csr_free(&W); emb_free(&Y);
    return 0;
}
