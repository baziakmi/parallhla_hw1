/* One-gradient-step driver:  tsne_<backend> --w graph.mtx [--y0 y0.f64] [options] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ext.h"
#include "io_verify.h"
#include "mem.h"

static const char *PHASE_NAME[PH_COUNT] = {
    "1a bisect + Pcond", "1b symmetrize", "2  attraction", "3a tree build",
    "3b centers of mass", "3c BH walk + Z", "4  gradient", "   direct O(n^2)"
};

static void usage(void)
{
    fprintf(stderr,
        "usage: tsne_%s (--w graph.mtx | --wbin graph.csr) [--y0 y0.f64] [options]\n"
        "  --wbin FILE        graph in the binary CSR layout (tools/mat2tsne.py writes it); much faster than .mtx\n"
        "  --ref DIR          compare beta, F_attr, F_rep, Z with reference files (beta.f64 fattr.f64 frep.f64 z.f64)\n"
        "  --y0 FILE          raw float64 [n][2]; default: N(0,--ystd^2) random (seed --yseed)\n"
        "  --out DIR          export beta, P, f_attr, f_rep, Z, grad (+ *_direct) to DIR\n"
        "  --perplexity X(30) --theta X(0.5) --tol X(1e-5) --iters N(200) --maxdepth N(32)\n"
        "  --w-is-sqdist      W holds squared distances (default: distances)\n"
        "  --threads N(1)     --chunk-rows N(64)  --chunk-pts N(64)\n"
        "  --sched static|dynamic|guided (dynamic)   OpenMP schedule of the irregular loops\n"
        "  --qt-big N(16384)  nodes above N points are partitioned cooperatively (OpenMP)\n"
        "  --reps N(1)        repetitions; best-of-N phase times are reported\n"
        "  --z-reducer        (cilk) sum Z with a cilk_reducer instead of fixed blocks\n"
        "  --direct           also run the O(n^2) reference and compare\n"
        "  --no-bh            skip Steps 3a-3c/4 (direct only)\n", backend_name());
    exit(2);
}

/* Compare one array with a reference file; prints relative L2 / max abs / #entries off by more than 1e-3 (relative). */
static void compare_ref(const char *dir, const char *file, const char *label, const real_t *mine, size_t n)
{
    char path[1024]; real_t *ref; size_t cnt, i, off = 0; DiffStats d;
    snprintf(path, sizeof path, "%s/%s", dir, file);
    if (io_read_f64(path, &ref, &cnt)) return;
    if (cnt != n) { printf("  %-24s size mismatch (ref %zu vs %zu)\n", label, cnt, n); xfree(ref); return; }
    d = diff_arrays(mine, ref, n);
    for (i = 0; i < n; ++i) {
        const double m = fmax(fabs(mine[i]), fabs(ref[i]));
        if (fabs(mine[i] - ref[i]) > 1e-3 * m && fabs(mine[i] - ref[i]) > 1e-14) ++off;
    }
    printf("  %-24s rel L2 = %.3e   max abs = %.3e   entries >1e-3 rel: %zu / %zu\n", label, d.rel_l2, d.max_abs, off, n);
    xfree(ref);
}

static int export_all(const char *dir, const TsneOutputs *O, const TsneDirect *D, const AdaptiveQuadtree *Tr, vid_t nn, int do_bh, int do_direct)
{
    char path[1024];
    const size_t n = (size_t)nn;
    int rc = io_mkdir(dir);
#define OUTP(name) (snprintf(path, sizeof path, "%s/%s", dir, name), path)
    rc |= io_write_f64(OUTP("beta.f64"), O->beta, n);
    rc |= io_write_csr(OUTP("P.csr"), &O->P);
    rc |= io_write_f64(OUTP("fattr.f64"), O->F_attr, 2 * n);
    if (do_bh) {
        rc |= io_write_f64(OUTP("frep.f64"), O->F_rep, 2 * n);
        rc |= io_write_f64(OUTP("z.f64"), &O->Z, 1);
        rc |= io_write_f64(OUTP("grad.f64"), O->grad, 2 * n);
        {   /* byte-exact tree dump: n_nodes, n_levels, level_start[], node[], old_points[] */
            FILE *f = fopen(OUTP("tree.bin"), "wb");
            if (!f) rc |= 1;
            else {
                fwrite(&Tr->n_nodes, sizeof(int32_t), 1, f); fwrite(&Tr->n_levels, sizeof(int), 1, f);
                fwrite(Tr->level_start, sizeof(int32_t), (size_t)Tr->n_levels + 1, f);
                fwrite(Tr->node, sizeof(QTNode), (size_t)Tr->n_nodes, f);
                fwrite(Tr->old_points, sizeof(vid_t), n, f);
                fclose(f);
            }
        }
    }
    if (do_direct) {
        rc |= io_write_f64(OUTP("frep_direct.f64"), D->F_rep, 2 * n);
        rc |= io_write_f64(OUTP("z_direct.f64"), &D->Z, 1);
        rc |= io_write_f64(OUTP("grad_direct.f64"), D->grad, 2 * n);
    }
#undef OUTP
    return rc;
}

int main(int argc, char **argv)
{
    const char *wpath = NULL, *wbin = NULL, *ypath = NULL, *outdir = NULL, *refdir = NULL;
    int reps = 1, do_bh = 1, do_direct = 0, a, rep, k;
    unsigned long long yseed = 1; double ystd = 1.0;
    Params prm;
    CSRMatrix W;
    Embedding Y;
    TsneOutputs O;
    TsneDirect D;
    AdaptiveQuadtree Tr;
    PhaseTimers T;
    vid_t mind, maxd; double meand;

    params_default(&prm);
    for (a = 1; a < argc; ++a) {
#define IS(s) (strcmp(argv[a], s) == 0)
#define NEXT() (a + 1 < argc ? argv[++a] : (usage(), (char *)NULL))
        if      (IS("--w"))          wpath = NEXT();
        else if (IS("--wbin"))       wbin = NEXT();
        else if (IS("--ref"))        refdir = NEXT();
        else if (IS("--y0"))         ypath = NEXT();
        else if (IS("--out"))        outdir = NEXT();
        else if (IS("--perplexity")) prm.u = atof(NEXT());
        else if (IS("--theta"))      prm.th = atof(NEXT());
        else if (IS("--tol"))        prm.bisect_tol = atof(NEXT());
        else if (IS("--iters"))      prm.bisect_max_iter = atoi(NEXT());
        else if (IS("--maxdepth"))   prm.tree_max_depth = atoi(NEXT());
        else if (IS("--threads"))    prm.nthreads = atoi(NEXT());
        else if (IS("--chunk-rows")) prm.chunk_rows = atoi(NEXT());
        else if (IS("--chunk-pts"))  prm.chunk_pts = atoi(NEXT());
        else if (IS("--w-is-sqdist")) prm.w_is_sqdist = 1;
        else if (IS("--sched")) {
            const char *v = NEXT();
            prm.sched_kind = !strcmp(v, "static") ? 0 : !strcmp(v, "guided") ? 2 : 1;
            if (strcmp(v, "static") && strcmp(v, "dynamic") && strcmp(v, "guided")) usage();
        }
        else if (IS("--qt-big"))     prm.qt_big_node = atoi(NEXT());
        else if (IS("--reps"))       reps = atoi(NEXT());
        else if (IS("--yseed"))      yseed = strtoull(NEXT(), NULL, 10);
        else if (IS("--ystd"))       ystd = atof(NEXT());
        else if (IS("--direct"))     do_direct = 1;
        else if (IS("--z-reducer"))  tsne_opt_z_reducer = 1;
        else if (IS("--no-bh"))      do_bh = 0;
        else usage();
    }
    if ((!wpath && !wbin) || (!do_bh && !do_direct) || reps < 1 || prm.tree_max_depth < 1 ||
        prm.tree_max_depth > QT_MAX_DEPTH_LIMIT) usage();

    if ((wbin ? csr_read_bin(wbin, &W) : csr_read_mtx(wpath, &W)) || csr_validate(&W)) return 1;
    if (ypath) {
        if (io_read_embedding(ypath, &Y)) return 1;
        if (Y.n != W.n_rows) { fprintf(stderr, "Y0 has %d rows, W has %d\n", (int)Y.n, (int)W.n_rows); return 1; }
    } else {
        Rng r; vid_t i;
        rng_seed(&r, yseed);
        emb_alloc(&Y, W.n_rows);
        for (i = 0; i < 2 * W.n_rows; ++i) Y.xy[i] = ystd * rng_normal(&r);
    }
    csr_row_degree_stats(&W, &mind, &maxd, &meand);
    printf("backend=%s threads=%d n=%d nnz(W)=%lld deg[min/mean/max]=%d/%.1f/%d perp=%g theta=%g sched=%s,%d\n",
           backend_name(), prm.nthreads, (int)W.n_rows, (long long)W.nnz, (int)mind, meand, (int)maxd,
           prm.u, prm.th,
           prm.sched_kind == 0 ? "static" : prm.sched_kind == 2 ? "guided" : "dynamic", prm.chunk_rows);

    backend_init(prm.nthreads);
    outputs_alloc(&O, &D, W.n_rows);
    memset(&Tr, 0, sizeof Tr);
    if (do_bh) qt_init(&Tr, W.n_rows, prm.tree_max_depth);
    timers_init(&T);
    for (rep = 0; rep < reps; ++rep) {
        tsne_pipeline(&W, &Y, &prm, &O, &D, &Tr, &T, do_bh, do_direct);
        timers_end_rep(&T);
    }

    printf("\n%-22s %12s\n", "phase", "best [s]");
    for (k = 0; k < PH_COUNT; ++k)
        if (T.best[k] < 1e299) printf("%-22s %12.6f\n", PHASE_NAME[k], T.best[k]);
    printf("\nP nnz=%lld  bisect unconverged rows=%d  Z=%.10g\n", (long long)O.P.nnz, T.bisect_unconverged,
           do_bh ? O.Z : D.Z);
    if (do_bh)
        printf("tree: nodes=%d levels=%d  walk: visited/pt=%.1f leaf-visits/pt=%.2f\n", (int)Tr.n_nodes,
               Tr.n_levels, (double)T.bh_nodes_visited / W.n_rows, (double)T.bh_leaf_pairs / W.n_rows);
    if (do_bh && do_direct) {
        DiffStats d = diff_arrays(O.F_rep, D.F_rep, 2 * (size_t)W.n_rows);
        DiffStats g = diff_arrays(O.grad, D.grad, 2 * (size_t)W.n_rows);
        printf("BH vs direct: |dZ|/Z=%.3e  f_rep relL2=%.3e  grad relL2=%.3e\n",
               fabs(O.Z - D.Z) / D.Z, d.rel_l2, g.rel_l2);
    }
    printf("CSV,%s,%d,%d,%lld,%lld,%g,%g", backend_name(), prm.nthreads, (int)W.n_rows,
           (long long)W.nnz, (long long)O.P.nnz, prm.u, prm.th);
    for (k = 0; k < PH_COUNT; ++k) printf(",%.9f", T.best[k] < 1e299 ? T.best[k] : 0.0);
    printf(",%lld,%lld,%d,%d\n", T.bh_nodes_visited, T.bh_leaf_pairs, T.qt_levels, T.bisect_unconverged);

    if (refdir) {
        const size_t N = (size_t)W.n_rows; real_t *z; size_t zc; char zp[1024];
        printf("\ncomparison with reference in %s  (run: theta=%g perplexity=%g)\n", refdir, prm.th, prm.u);
        compare_ref(refdir, "beta.f64", "beta", O.beta, N);
        compare_ref(refdir, "fattr.f64", "F_attr", O.F_attr, 2 * N);
        if (do_bh) compare_ref(refdir, "frep.f64", "F_rep (Barnes-Hut)", O.F_rep, 2 * N);
        if (do_direct) compare_ref(refdir, "frep.f64", "F_rep (direct O(n^2))", D.F_rep, 2 * N);
        snprintf(zp, sizeof zp, "%s/z.f64", refdir);
        if (!io_read_f64(zp, &z, &zc) && zc == 1) {
            if (do_bh) printf("  %-24s ours = %.10g  ref = %.10g  rel err = %.3e\n", "Z (Barnes-Hut)", O.Z, z[0], fabs(O.Z - z[0]) / z[0]);
            if (do_direct) printf("  %-24s ours = %.10g  ref = %.10g  rel err = %.3e\n", "Z (direct O(n^2))", D.Z, z[0], fabs(D.Z - z[0]) / z[0]);
            xfree(z);
        }
    }
    if (outdir && export_all(outdir, &O, &D, &Tr, W.n_rows, do_bh, do_direct)) return 1;
    outputs_free(&O, &D);
    if (do_bh) qt_free(&Tr);
    csr_free(&W); emb_free(&Y);
    backend_shutdown();
    return 0;
}
