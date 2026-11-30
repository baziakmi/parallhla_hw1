/* Sequential baseline: every step is a plain loop over the shared kernels in kernels.h. */
#include <string.h>
#include "ext.h"
#include "kernels_ext.h"
#include "mem.h"

const char *backend_name(void) { return "seq"; }
void backend_init(int nthreads) { (void)nthreads; }
void backend_shutdown(void) {}
void backend_configure(const Params *prm) { (void)prm; }

void step1_compute_P(const CSRMatrix *W, const Params *prm,
                     real_t *beta, CSRMatrix *P, PhaseTimers *T)
{
    const vid_t n = W->n_rows;
    const real_t twon = 2.0 * (real_t)n;
    CSRMatrix Pc, PT;
    vid_t i;
    int unconv = 0;
    eid_t nnz;

    /* ---- 1a: beta bisection + conditional probabilities (same pattern as W) ---- */
    TIMER_START(bis);
    csr_alloc(&Pc, n, n, W->nnz);
    memcpy(Pc.row_ptr, W->row_ptr, ((size_t)n + 1) * sizeof(eid_t));
    memcpy(Pc.col_idx, W->col_idx, (size_t)W->nnz * sizeof(vid_t));
    for (i = 0; i < n; ++i) {
        const eid_t s = W->row_ptr[i];
        if (!perplexity_row_ref(W->val + s, (vid_t)(W->row_ptr[i + 1] - s), prm, Pc.val + s, &beta[i]))
            ++unconv;
    }
    T->bisect_unconverged = unconv;
    TIMER_STOP(T, PH_P_BISECT, bis);

    /* ---- 1b: transpose, count union, scan, merge-fill ---- */
    TIMER_START(sym);
    csr_transpose_seq(&Pc, &PT);
    csr_alloc(P, n, n, 0);
    for (i = 0; i < n; ++i) P->row_ptr[i + 1] = symm_row_count(&Pc, &PT, i);
    for (i = 0; i < n; ++i) P->row_ptr[i + 1] += P->row_ptr[i];
    nnz = P->row_ptr[n];
    csr_resize_nnz(P, nnz);
    for (i = 0; i < n; ++i) symm_row_fill(&Pc, &PT, i, twon, P->row_ptr[i], P->col_idx, P->val);
    TIMER_STOP(T, PH_P_SYMM, sym);

    csr_free(&Pc); csr_free(&PT);
}

void step2_attraction(const CSRMatrix *P, const Embedding *Y, real_t *f_attr, PhaseTimers *T)
{
    vid_t i;
    TIMER_START(att);
    for (i = 0; i < P->n_rows; ++i)
        attr_row(P, Y->xy, i, &f_attr[2 * (size_t)i], &f_attr[2 * (size_t)i + 1]);
    TIMER_STOP(T, PH_ATTR, att);
}

void step3a_build_tree(const Embedding *Y, const Params *prm, AdaptiveQuadtree *Tr, PhaseTimers *T)
{
    const vid_t n = Y->n;
    int32_t *cnt, *cstart;
    int L;
    (void)prm;
    TIMER_START(bld);
    qt_setup_root(Tr, Y);
    cnt    = (int32_t *)xmalloc(4 * (size_t)n * sizeof(int32_t));   /* frontier <= n nodes per level */
    cstart = (int32_t *)xmalloc(((size_t)n + 1) * sizeof(int32_t));

    for (L = 0; L < Tr->max_depth; ++L) {
        const int32_t f0 = Tr->level_start[L], nf = Tr->level_start[L + 1] - f0;
        int32_t f, total = 0;
        for (f = 0; f < nf; ++f)                                   /* pass A */
            if (!Tr->node[f0 + f].is_leaf) qt_partition_node(Tr, Y->xy, f0 + f, cnt + 4 * (size_t)f);
        for (f = 0; f < nf; ++f) {                                 /* exclusive scan */
            cstart[f] = total;
            if (!Tr->node[f0 + f].is_leaf) total += qt_nonempty(cnt + 4 * (size_t)f);
        }
        if (total == 0) break;
        qt_reserve_nodes(Tr, Tr->n_nodes + total);                 /* single-threaded sync point */
        for (f = 0; f < nf; ++f)                                   /* pass B */
            if (!Tr->node[f0 + f].is_leaf)
                qt_emit_children(Tr, f0 + f, cnt + 4 * (size_t)f, Tr->n_nodes + cstart[f], Tr->max_depth);
        Tr->n_nodes += total;
        Tr->n_levels = L + 2;
        Tr->level_start[L + 2] = Tr->n_nodes;
    }
    qt_finish(Tr, Y);
    xfree(cnt); xfree(cstart);
    T->qt_levels = Tr->n_levels;
    TIMER_STOP(T, PH_QT_BUILD, bld);
}

void step3b_centers_of_mass(AdaptiveQuadtree *Tr, PhaseTimers *T)
{
    int L;
    TIMER_START(com);
    for (L = Tr->n_levels - 1; L >= 0; --L) {
        int32_t id;
        for (id = Tr->level_start[L]; id < Tr->level_start[L + 1]; ++id) qt_com_node(Tr, id);
    }
    TIMER_STOP(T, PH_QT_COM, com);
}

void step3c_bh_walk(const AdaptiveQuadtree *Tr, const Params *prm,
                    real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T)
{
    const real_t th2 = prm->th * prm->th;
    long long nv = 0, nl = 0;
    vid_t s;
    TIMER_START(walk);
    for (s = 0; s < Tr->n; ++s) {                                  /* tree order => spatial locality */
        const size_t i = (size_t)Tr->old_points[s];
        bh_walk_slot(Tr, s, th2, &rep_raw[2 * i], &rep_raw[2 * i + 1], &z_part[i], &nv, &nl);
    }
    *Z = z_reduce_seq(z_part, Tr->n);
    T->bh_nodes_visited = nv; T->bh_leaf_pairs = nl;
    TIMER_STOP(T, PH_BH_WALK, walk);
}

void step4_gradient(const real_t *f_attr, const real_t *rep_raw, real_t Z, vid_t n,
                    real_t *f_rep, real_t *grad, PhaseTimers *T)
{
    TIMER_START(grd);
    grad_range(f_attr, rep_raw, Z, 0, 2 * (eid_t)n, f_rep, grad);
    TIMER_STOP(T, PH_GRAD, grd);
}

void direct_repulsion(const Embedding *Y, real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T)
{
    vid_t i;
    TIMER_START(dir);
    for (i = 0; i < Y->n; ++i)
        direct_point(Y->xy, Y->n, i, &rep_raw[2 * (size_t)i], &rep_raw[2 * (size_t)i + 1], &z_part[i]);
    *Z = z_reduce_seq(z_part, Y->n);
    TIMER_STOP(T, PH_DIRECT_REP, dir);
}
