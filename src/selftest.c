/* Math / structure verification of the sequential pipeline (Phase 2). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ext.h"
#include "io_verify.h"
#include "kernels_ext.h"
#include "mem.h"

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...) do { ++g_checks; if (!(cond)) { ++g_fail; printf("  FAIL [line %d]: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void test_params(Params *p)
{
    params_default(p);
    p->qt_big_node = 64;      /* force the cooperative-partition path of parallel backends */
}

typedef struct { TsneOutputs O; TsneDirect D; AdaptiveQuadtree Tr; PhaseTimers T; } Run;

static void run_start(Run *R, const CSRMatrix *W, const Embedding *Y, const Params *prm, int bh, int direct)
{
    outputs_alloc(&R->O, &R->D, Y->n);
    qt_init(&R->Tr, Y->n, prm->tree_max_depth);
    timers_init(&R->T);
    tsne_pipeline(W, Y, prm, &R->O, &R->D, &R->Tr, &R->T, bh, direct);
}
static void run_end(Run *R) { outputs_free(&R->O, &R->D); qt_free(&R->Tr); }

/* ---------- independent perplexity check (no shift trick, direct entropy formula) ---------- */
static void check_perplexity(const CSRMatrix *W, const real_t *beta, const Params *prm)
{
    vid_t i; int checked = 0, bad = 0; double worst = 0.0;
    for (i = 0; i < W->n_rows; ++i) {
        const eid_t s = W->row_ptr[i], t = W->row_ptr[i + 1], deg = t - s;
        double m = 1e300, S = 0.0, H = 0.0; eid_t e;
        if (deg < 2 || log((double)deg) - A2_EPS <= log(prm->u)) continue;
        for (e = s; e < t; ++e) { double d = prm->w_is_sqdist ? W->val[e] : W->val[e] * W->val[e]; if (d < m) m = d; }
        for (e = s; e < t; ++e) { double d = prm->w_is_sqdist ? W->val[e] : W->val[e] * W->val[e]; S += exp(-beta[i] * (d - m)); }
        for (e = s; e < t; ++e) {
            double d = prm->w_is_sqdist ? W->val[e] : W->val[e] * W->val[e];
            double p = exp(-beta[i] * (d - m)) / S;
            if (p > 0.0) H -= p * log(p);
        }
        ++checked;
        if (fabs(H - log(prm->u)) > worst) worst = fabs(H - log(prm->u));
        if (fabs(H - log(prm->u)) > 5.0 * prm->bisect_tol) ++bad;
    }
    printf("  perplexity: %d rows checked, worst |H - log(perp)| = %.2e\n", checked, worst);
    CHECK(bad == 0, "%d rows miss the target entropy", bad);
}

static void check_P(const CSRMatrix *P, vid_t n, int expect_unit_sum)
{
    vid_t i; int diag = 0; eid_t e; double mn = 1e300; long long zeros = 0;
    CHECK(csr_validate(P) == 0, "P is not a valid sorted CSR");
    CHECK(csr_is_symmetric_exact(P), "P is not bitwise symmetric");
    for (i = 0; i < n; ++i)
        for (e = P->row_ptr[i]; e < P->row_ptr[i + 1]; ++e) { if (P->col_idx[e] == i) ++diag; if (P->val[e] < mn) mn = P->val[e]; if (P->val[e] == 0.0) ++zeros; }
    CHECK(diag == 0, "P has %d diagonal entries", diag);
    CHECK(P->nnz == 0 || mn >= 0.0, "P has negative entries");
    if (zeros) printf("  note: %lld stored zeros in P (exp underflow for far neighbours, harmless)\n", zeros);
    if (expect_unit_sum) {
        double s = csr_sum(P);
        printf("  P: nnz=%lld sum=%.15f\n", (long long)P->nnz, s);
        CHECK(fabs(s - 1.0) < 1e-12, "sum(P)=%.15f != 1", s);
    }
}

/* ---------- full structural audit of the quadtree ---------- */
static void check_tree(const AdaptiveQuadtree *T, const Embedding *Y, const char *label)
{
    const vid_t n = T->n; vid_t s; int32_t id; int L, k;
    unsigned char *seen = (unsigned char *)calloc((size_t)n, 1);
    long long leaf_pts = 0; int bad = 0;
    double scale = 1.0 + fabs(T->root_cx) + fabs(T->root_cy) + T->root_half;
    printf("  tree[%s]: nodes=%d levels=%d\n", label, (int)T->n_nodes, T->n_levels);
    for (s = 0; s < n; ++s) { CHECK(T->old_points[s] >= 0 && T->old_points[s] < n && !seen[T->old_points[s]], "perm not a permutation"); seen[T->old_points[s]] = 1; }
    for (s = 0; s < n; ++s) {
        CHECK(T->new_points[T->old_points[s]] == s, "rank is not the inverse of perm");
        CHECK(T->ys[2 * (size_t)s] == Y->xy[2 * (size_t)T->old_points[s]] && T->ys[2 * (size_t)s + 1] == Y->xy[2 * (size_t)T->old_points[s] + 1], "ys mismatch");
    }
    CHECK(T->node[0].point_count == n && T->node[0].qt_start == 0, "root range");
    CHECK(T->level_start[T->n_levels] == T->n_nodes, "level_start end");
    for (L = 0; L < T->n_levels; ++L)
        for (id = T->level_start[L]; id < T->level_start[L + 1]; ++id) {
            const QTNode *nd = &T->node[id]; const QTGeom *g = &T->geom[id];
            real_t mx = 0, my = 0; vid_t t; int32_t sum = 0, nxt = nd->qt_start;
            if (nd->level != L) ++bad;
            if (nd->point_count < 1 || nd->qt_start < 0 || nd->qt_start + nd->point_count > n) { ++bad; continue; }
            if (nd->is_leaf != (nd->point_count <= 1 || nd->level == T->max_depth)) ++bad;
            for (t = nd->qt_start; t < nd->qt_start + nd->point_count; ++t) {
                double x = T->ys[2 * (size_t)t], y = T->ys[2 * (size_t)t + 1];
                if (fabs(x - g->cx) > g->half * (1 + 1e-9) + 1e-12 * scale || fabs(y - g->cy) > g->half * (1 + 1e-9) + 1e-12 * scale) ++bad;
                mx += x; my += y;
            }
            mx /= nd->point_count; my /= nd->point_count;
            if (fabs(nd->node_x - mx) > 1e-12 * scale || fabs(nd->node_y - my) > 1e-12 * scale) ++bad;
            if (fabs(nd->size2 - 4.0 * g->half * g->half) > 1e-12 * nd->size2) ++bad;
            if (nd->is_leaf) {
                leaf_pts += nd->point_count;
                for (k = 0; k < 4; ++k) if (nd->child[k] != QT_NONE) ++bad;
            } else {
                for (k = 0; k < 4; ++k) {
                    int32_t c = nd->child[k];
                    if (c == QT_NONE) continue;
                    if (c <= id || T->node[c].level != nd->level + 1 || T->node[c].qt_start != nxt) { ++bad; continue; }
                    nxt += T->node[c].point_count; sum += T->node[c].point_count;
                    if (fabs(T->geom[c].half - 0.5 * g->half) > 1e-15 * g->half) ++bad;
                }
                if (sum != nd->point_count) ++bad;
            }
        }
    CHECK(bad == 0, "%d structural violations in the tree", bad);
    CHECK(leaf_pts == n, "leaf point count %lld != n", leaf_pts);
    free(seen);
}

/* ---------- BH accuracy vs theta ---------- */
static void check_bh_accuracy(Run *R, const Params *prm0, const char *label, double tol_z05, double tol_rep05)
{
    static const double th[] = { 1.0, 0.7, 0.5, 0.3, 0.1, 0.0 };
    const size_t n = (size_t)R->Tr.n; int k; double e_prev = 1e300, e_first = 0, e_05_z = 0, e_05_r = 0;
    real_t *rep = (real_t *)xmalloc(2 * n * sizeof(real_t)), *zp = (real_t *)xmalloc(n * sizeof(real_t));
    PhaseTimers T; Params prm = *prm0;
    timers_init(&T);
    printf("  BH vs direct [%s]    theta   |dZ|/Z      rep relL2    nodes/pt\n", label);
    for (k = 0; k < 6; ++k) {
        real_t Z; double ez, er; DiffStats d;
        prm.th = th[k];
        timers_begin_rep(&T);
        step3c_bh_walk(&R->Tr, &prm, rep, zp, &Z, &T);
        ez = fabs(Z - R->D.Z) / R->D.Z;
        d = diff_arrays(rep, R->D.rep_raw, 2 * n); er = d.rel_l2;
        printf("                              %4.2f   %.3e   %.3e   %.1f\n", th[k], ez, er, (double)T.bh_nodes_visited / (double)n);
        if (k == 0) e_first = er;
        if (th[k] == 0.5) { e_05_z = ez; e_05_r = er; }
        if (th[k] == 0.0) {
            CHECK(ez < 1e-12 && er < 1e-11, "theta=0 must reproduce the direct sum (|dZ|/Z=%.2e relL2=%.2e)", ez, er);
            CHECK(T.bh_leaf_pairs > 0, "no leaf visits");
        }
        e_prev = er;
    }
    (void)e_prev;
    CHECK(e_05_z < tol_z05 && e_05_r < tol_rep05, "theta=0.5 too inaccurate: dZ/Z=%.2e rep=%.2e", e_05_z, e_05_r);
    CHECK(e_first > e_05_r, "error did not shrink from theta=1.0 to 0.5");
    xfree(rep); xfree(zp);
}

/* ---------- finite-difference check of the gradient (KL cost) ---------- */
static double kl_cost(const CSRMatrix *P, const real_t *xy, vid_t n)
{
    double Z = 0.0, C = 0.0, S = 0.0; vid_t i, j; eid_t e;
    for (i = 0; i < n; ++i) for (j = 0; j < n; ++j) if (i != j) {
        double dx = xy[2 * i] - xy[2 * j], dy = xy[2 * i + 1] - xy[2 * j + 1]; Z += 1.0 / (1.0 + dx * dx + dy * dy); }
    for (i = 0; i < n; ++i) for (e = P->row_ptr[i]; e < P->row_ptr[i + 1]; ++e) {
        const vid_t jj = P->col_idx[e]; double p = P->val[e];
        double dx = xy[2 * i] - xy[2 * jj], dy = xy[2 * i + 1] - xy[2 * jj + 1];
        C += p * (log(p) + log(1.0 + dx * dx + dy * dy)); S += p;
    }
    return C + S * log(Z);
}
static void test_fd_gradient(void)
{
    CSRMatrix W; Embedding Y; Params prm; Run R; int t; double gmax = 0.0, worst = 0.0; const double h = 1e-5;
    printf("[fd gradient] n=120 k=15\n");
    test_params(&prm); prm.u = 8.0;
    CHECK(gen_clustered_knn(120, 15, 4, 6, 11, &W, &Y) == 0, "gen");
    run_start(&R, &W, &Y, &prm, 0, 1);
    for (t = 0; t < 240; ++t) if (fabs(R.D.grad[t]) > gmax) gmax = fabs(R.D.grad[t]);
    for (t = 0; t < 12; ++t) {
        const int idx = (37 * t + 5) % 240; real_t *xy = Y.xy; double save = xy[idx], cp, cm, fd;
        xy[idx] = save + h; cp = kl_cost(&R.O.P, xy, Y.n);
        xy[idx] = save - h; cm = kl_cost(&R.O.P, xy, Y.n);
        xy[idx] = save; fd = (cp - cm) / (2 * h);
        if (fabs(fd - R.D.grad[idx]) > worst) worst = fabs(fd - R.D.grad[idx]);
    }
    printf("  max|grad|=%.3e  worst |FD - analytic| = %.3e\n", gmax, worst);
    CHECK(worst < 1e-6 * gmax, "finite differences disagree with 4(F_attr - F_rep)");
    {   /* momentum conservation: sum_i grad_i = 0 */
        double sx = 0, sy = 0; vid_t i;
        for (i = 0; i < Y.n; ++i) { sx += R.D.grad[2 * i]; sy += R.D.grad[2 * i + 1]; }
        printf("  sum_i grad_i = (%.2e, %.2e)\n", sx, sy);
        CHECK(fabs(sx) < 1e-12 * gmax * Y.n && fabs(sy) < 1e-12 * gmax * Y.n, "gradient does not sum to zero");
    }
    run_end(&R); csr_free(&W); emb_free(&Y);
}

static void test_knn(void)
{
    CSRMatrix W; Embedding Y; Params prm; Run R; vid_t i;
    printf("[clustered kNN] n=2000 k=30 perp=10\n");
    test_params(&prm); prm.u = 10.0;
    CHECK(gen_clustered_knn(2000, 30, 8, 8, 1, &W, &Y) == 0, "gen");
    CHECK(csr_validate(&W) == 0, "W invalid");
    run_start(&R, &W, &Y, &prm, 1, 1);
    check_perplexity(&W, R.O.beta, &prm);
    CHECK(R.T.bisect_unconverged == 0, "%d rows unconverged", R.T.bisect_unconverged);
    check_P(&R.O.P, Y.n, 1);
    check_tree(&R.Tr, &Y, "knn");
    CHECK(R.O.Z > 0 && R.D.Z > 0, "Z must be positive");
    check_bh_accuracy(&R, &prm, "knn", 2e-2, 1e-1);
    for (i = 0; i < Y.n; ++i) CHECK(isfinite(R.O.grad[2 * i]) && isfinite(R.O.grad[2 * i + 1]), "non-finite gradient at %d", (int)i);
    run_end(&R); csr_free(&W); emb_free(&Y);
}

static void test_binary_weights(void)
{
    CSRMatrix W; Embedding Y; Params prm; Run R; eid_t e; vid_t i; int finite = 1;
    printf("[pattern-only W (A3)] n=500 k=20, all weights 1\n");
    test_params(&prm);
    CHECK(gen_clustered_knn(500, 20, 5, 4, 3, &W, &Y) == 0, "gen");
    for (e = 0; e < W.nnz; ++e) W.val[e] = 1.0;
    run_start(&R, &W, &Y, &prm, 1, 0);
    for (i = 0; i < W.n_rows; ++i) if (!isfinite(R.O.beta[i])) finite = 0;
    printf("  unconverged rows = %d (expected all %d: uniform rows, beta=0)\n", R.T.bisect_unconverged, (int)W.n_rows);
    CHECK(finite, "non-finite beta");
    CHECK(R.T.bisect_unconverged == W.n_rows, "uniform rows should all hit the A2 clamp");
    check_P(&R.O.P, Y.n, 1);
    run_end(&R); csr_free(&W); emb_free(&Y);
}

static void test_powerlaw(void)
{
    CSRMatrix W; Embedding Y; Params prm; Run R; vid_t mn, mx; double mean;
    printf("[power-law degrees] n=3000 dmin=4\n");
    test_params(&prm); prm.u = 5.0;
    CHECK(gen_powerlaw_graph(3000, 4, 1.5, 5, &W, &Y) == 0, "gen");
    CHECK(csr_validate(&W) == 0, "W invalid");
    csr_row_degree_stats(&W, &mn, &mx, &mean);
    printf("  deg min/mean/max = %d/%.1f/%d\n", (int)mn, mean, (int)mx);
    CHECK(mx > 8 * mean, "degree skew expected");
    run_start(&R, &W, &Y, &prm, 1, 1);
    check_perplexity(&W, R.O.beta, &prm);
    check_P(&R.O.P, Y.n, 1);
    check_tree(&R.Tr, &Y, "powerlaw");
    check_bh_accuracy(&R, &prm, "powerlaw", 2e-2, 1e-1);
    run_end(&R); csr_free(&W); emb_free(&Y);
}

static void test_duplicates(void)
{
    CSRMatrix W; Embedding Y; Params prm; Run R; vid_t i; double nn;
    printf("[duplicate coordinates] n=800, 30%% copied points\n");
    test_params(&prm); prm.u = 8.0;
    CHECK(gen_clustered_knn(800, 20, 6, 6, 9, &W, &Y) == 0, "gen");
    gen_embedding_duplicates(&Y, 0.30, 4);
    run_start(&R, &W, &Y, &prm, 1, 1);
    check_tree(&R.Tr, &Y, "dups");
    check_bh_accuracy(&R, &prm, "dups", 2e-2, 1e-1);
    run_end(&R);
    printf("[all points identical] n=800 -> chain of max_depth cells\n");
    for (i = 0; i < 2 * Y.n; ++i) Y.xy[i] = 0.25;
    run_start(&R, &W, &Y, &prm, 1, 1);
    check_tree(&R.Tr, &Y, "identical");
    nn = (double)Y.n * (Y.n - 1);
    printf("  Z=%.6f expected %.6f, tree levels=%d (max_depth+1=%d)\n", R.O.Z, nn, R.Tr.n_levels, prm.tree_max_depth + 1);
    CHECK(fabs(R.O.Z - nn) < 1e-9 * nn, "Z for identical points");
    CHECK(R.Tr.n_levels == prm.tree_max_depth + 1, "max-depth safety limit not reached");
    for (i = 0; i < 2 * Y.n; ++i) CHECK(R.O.rep_raw[i] == 0.0, "repulsion must vanish");
    CHECK(R.O.Z == R.D.Z, "BH and direct Z differ for identical points");
    run_end(&R); csr_free(&W); emb_free(&Y);
}

static void test_reproducible(void)
{
    CSRMatrix W; Embedding Y; Params prm; Run A, B; size_t n;
    printf("[bitwise reproducibility of two runs]\n");
    test_params(&prm); prm.u = 10.0;
    CHECK(gen_clustered_knn(1500, 25, 7, 8, 21, &W, &Y) == 0, "gen");
    n = (size_t)Y.n;
    run_start(&A, &W, &Y, &prm, 1, 1); run_start(&B, &W, &Y, &prm, 1, 1);
    CHECK(memcmp(A.O.beta, B.O.beta, n * 8) == 0, "beta");
    CHECK(A.O.P.nnz == B.O.P.nnz && memcmp(A.O.P.val, B.O.P.val, (size_t)A.O.P.nnz * 8) == 0, "P");
    CHECK(memcmp(A.O.F_attr, B.O.F_attr, 2 * n * 8) == 0, "f_attr");
    CHECK(memcmp(A.O.rep_raw, B.O.rep_raw, 2 * n * 8) == 0, "rep_raw");
    CHECK(A.O.Z == B.O.Z && A.D.Z == B.D.Z, "Z");
    CHECK(memcmp(A.O.grad, B.O.grad, 2 * n * 8) == 0, "grad");
    CHECK(A.Tr.n_nodes == B.Tr.n_nodes && memcmp(A.Tr.old_points, B.Tr.old_points, n * sizeof(vid_t)) == 0, "tree");
    run_end(&A); run_end(&B); csr_free(&W); emb_free(&Y);
}

static void test_ref_rows(void)
{
    Params prm; real_t w[12], p[12], beta; vid_t j; int ok;
    printf("[reference-compatible rows] beta=0 / uniform when perplexity >= degree or all weights equal\n");
    test_params(&prm); prm.u = 10.0; prm.w_is_sqdist = 1;
    for (j = 0; j < 10; ++j) w[j] = 0.1 + 0.05 * j;                       /* deg == u: target unreachable */
    ok = perplexity_row_ref(w, 10, &prm, p, &beta);
    CHECK(ok == 0 && beta == 0.0, "deg==u must give beta=0 (beta=%g)", beta);
    for (j = 0; j < 10; ++j) CHECK(p[j] == 0.1, "uniform p expected");
    for (j = 0; j < 12; ++j) w[j] = 0.7;                                  /* deg > u but all weights equal */
    ok = perplexity_row_ref(w, 12, &prm, p, &beta);
    CHECK(ok == 0 && beta == 0.0 && p[0] == 1.0 / 12.0, "all-equal row must give beta=0 uniform");
    for (j = 0; j < 12; ++j) w[j] = 0.1 + 0.07 * j;                       /* reachable: delegated to the user's kernel */
    ok = perplexity_row_ref(w, 12, &prm, p, &beta);
    {
        real_t H = 0.0; for (j = 0; j < 12; ++j) if (p[j] > 0) H -= p[j] * log(p[j]);
        CHECK(ok == 1 && beta > 0.0 && fabs(H - log(10.0)) < 1e-4, "reachable row must hit perplexity 10 (H=%g)", H);
    }
}

static void test_tiny(void)
{
    CSRMatrix W; Embedding Y; Params prm; Run R; int t;
    printf("[tiny graphs] n=3 (complete) and n=4 -- clamp path, no crashes, finite output\n");
    test_params(&prm); prm.th = 0.0;           /* theta=0: exact, so BH must equal direct */
    for (t = 3; t <= 4; ++t) {
        CHECK(gen_clustered_knn(t, t - 1, 1, 3, 2, &W, &Y) == 0, "gen");
        run_start(&R, &W, &Y, &prm, 1, 1);
        CHECK(isfinite(R.O.Z) && R.O.Z > 0 && fabs(R.O.Z - R.D.Z) < 1e-12 * R.D.Z, "Z n=%d", t);
        check_P(&R.O.P, Y.n, 1);
        check_tree(&R.Tr, &Y, "tiny");
        run_end(&R); csr_free(&W); emb_free(&Y);
    }
}

int main(void)
{
    const char *te = getenv("TSNE_THREADS");
    backend_init(te ? atoi(te) : 4);
    printf("backend: %s\n", backend_name());
    test_knn();
    test_binary_weights();
    test_powerlaw();
    test_duplicates();
    test_fd_gradient();
    test_reproducible();
    test_ref_rows();
    test_tiny();
    printf("\n%s: %d checks, %d failed\n", g_fail ? "SELFTEST FAILED" : "SELFTEST PASSED", g_checks, g_fail);
    backend_shutdown();
    return g_fail != 0;
}
