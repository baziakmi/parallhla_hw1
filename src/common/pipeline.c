#include <string.h>
#include "ext.h"
#include "mem.h"

int tsne_opt_z_reducer = 0;

void params_default(Params *p)
{
    p->u = 30.0; p->th = 0.5; p->bisect_tol = 1e-5; p->bisect_max_iter = 200;
    p->tree_max_depth = 32; p->nthreads = 1; p->chunk_rows = 64; p->chunk_pts = 64; p->w_is_sqdist = 0;
    p->sched_kind = 1; p->qt_big_node = 16384;
}

void outputs_alloc(TsneOutputs *O, TsneDirect *D, vid_t n)
{
    const size_t N = (size_t)n;
    memset(O, 0, sizeof *O);
    memset(D, 0, sizeof *D);
    O->beta = (real_t *)xcalloc(N * sizeof(real_t));
    O->F_attr = (real_t *)xcalloc(2 * N * sizeof(real_t));
    O->rep_raw = (real_t *)xcalloc(2 * N * sizeof(real_t));
    O->z_part = (real_t *)xcalloc(N * sizeof(real_t));
    O->F_rep = (real_t *)xcalloc(2 * N * sizeof(real_t));
    O->grad = (real_t *)xcalloc(2 * N * sizeof(real_t));
    D->rep_raw = (real_t *)xcalloc(2 * N * sizeof(real_t));
    D->z_part = (real_t *)xcalloc(N * sizeof(real_t));
    D->F_rep = (real_t *)xcalloc(2 * N * sizeof(real_t));
    D->grad = (real_t *)xcalloc(2 * N * sizeof(real_t));
}

void outputs_free(TsneOutputs *O, TsneDirect *D)
{
    xfree(O->beta); xfree(O->F_attr); xfree(O->rep_raw); xfree(O->z_part); xfree(O->F_rep); xfree(O->grad);
    xfree(D->rep_raw); xfree(D->z_part); xfree(D->F_rep); xfree(D->grad);
    if (O->P.row_ptr) csr_free(&O->P);
    memset(O, 0, sizeof *O);
    memset(D, 0, sizeof *D);
}

void tsne_pipeline(const CSRMatrix *W, const Embedding *Y, const Params *prm,
                   TsneOutputs *O, TsneDirect *D, AdaptiveQuadtree *Tr, PhaseTimers *T,
                   int do_bh, int do_direct)
{
    backend_configure(prm);
    timers_begin_rep(T);
    if (O->P.row_ptr) csr_free(&O->P);
    step1_compute_P(W, prm, O->beta, &O->P, T);
    step2_attraction(&O->P, Y, O->F_attr, T);
    if (do_bh) {
        step3a_build_tree(Y, prm, Tr, T);
        step3b_centers_of_mass(Tr, T);
        step3c_bh_walk(Tr, prm, O->rep_raw, O->z_part, &O->Z, T);
        step4_gradient(O->F_attr, O->rep_raw, O->Z, Y->n, O->F_rep, O->grad, T);
    }
    if (do_direct) {
        PhaseTimers scratch;                         /* keep PH_GRAD for the BH gradient only */
        timers_init(&scratch);
        direct_repulsion(Y, D->rep_raw, D->z_part, &D->Z, T);
        step4_gradient(O->F_attr, D->rep_raw, D->Z, Y->n, D->F_rep, D->grad, &scratch);
    }
}
