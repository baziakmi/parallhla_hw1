#ifndef TSNE_EXT_H
#define TSNE_EXT_H
/* Project extensions that are NOT in the user's headers (types/csr/quadtree/timers/backend/kernels/mem/io_verify
 * are used exactly as written by the user).  Everything the extra code needs beyond them is declared here. */
#include <string.h>
#include "types.h"
#include "csr.h"
#include "quadtree.h"
#include "timers.h"
#include "backend.h"

#define QT_MAX_DEPTH_LIMIT 60

/* ---- csr.c / io.c additions ---- */
void csr_resize_nnz(CSRMatrix *A, eid_t nnz);               /* re-allocs col_idx/val only */
int  csr_write_mtx(const char *path, const CSRMatrix *A);
int  csr_read_bin(const char *path, CSRMatrix *A);          /* P.csr layout of io_write_csr (fast path for big graphs) */

/* ---- quadtree.c additions (sequential helpers shared by all backends) ---- */
void qt_root_init(AdaptiveQuadtree *T, real_t minx, real_t maxx, real_t miny, real_t maxy);
void qt_setup_root(AdaptiveQuadtree *T, const Embedding *Y);   /* bbox + old_points = identity + root */
void qt_finish(AdaptiveQuadtree *T, const Embedding *Y);       /* new_points[] and ys[] from old_points[] */

/* ---- PhaseTimers helpers ---- */
static inline void timers_init(PhaseTimers *T)
{
    int k;
    memset(T, 0, sizeof *T);
    for (k = 0; k < PH_COUNT; ++k) T->best[k] = 1e300;
}
static inline void timers_begin_rep(PhaseTimers *T)
{
    memset(T->sec, 0, sizeof T->sec);
    T->bh_nodes_visited = T->bh_leaf_pairs = 0;
    T->qt_levels = T->bisect_unconverged = 0;
}
static inline void timers_end_rep(PhaseTimers *T)
{
    int k;
    for (k = 0; k < PH_COUNT; ++k)
        if (T->sec[k] > 0.0 && T->sec[k] < T->best[k]) T->best[k] = T->sec[k];
}

/* ---- O(n^2) reference results (kept apart from the user's TsneOutputs) ---- */
typedef struct {
    real_t *rep_raw;   /* 2n */
    real_t *z_part;    /* n  */
    real_t *F_rep;     /* 2n */
    real_t *grad;      /* 2n */
    real_t  Z;
} TsneDirect;

/* ---- options read only by some backends ---- */
extern int tsne_opt_z_reducer;      /* cilk: sum Z with a cilk_reducer (not bitwise reproducible); others ignore */

/* ---- per-run configuration + driver (pipeline.c) ---- */
void backend_configure(const Params *prm);     /* schedule / chunk options; called by tsne_pipeline */
void params_default(Params *p);
void outputs_alloc(TsneOutputs *O, TsneDirect *D, vid_t n);
void outputs_free(TsneOutputs *O, TsneDirect *D);
/* Steps 1-4 (if do_bh) and the direct reference into D (if do_direct). Tr must be qt_init'ed when do_bh. */
void tsne_pipeline(const CSRMatrix *W, const Embedding *Y, const Params *prm,
                   TsneOutputs *O, TsneDirect *D, AdaptiveQuadtree *Tr, PhaseTimers *T,
                   int do_bh, int do_direct);

#endif
