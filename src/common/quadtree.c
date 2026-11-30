#include <math.h>
#include <assert.h>
#include "ext.h"
#include "mem.h"

void qt_init(AdaptiveQuadtree *T, vid_t n, int max_depth)
{
    assert(n >= 1 && max_depth >= 1 && max_depth <= QT_MAX_DEPTH_LIMIT);
    memset(T, 0, sizeof *T);
    T->n = n;
    T->max_depth = max_depth;
    T->old_points    = (vid_t *)xmalloc((size_t)n * sizeof(vid_t));
    T->new_points    = (vid_t *)xmalloc((size_t)n * sizeof(vid_t));
    T->scratch = (vid_t *)xmalloc((size_t)n * sizeof(vid_t));
    T->ys      = (real_t *)xmalloc(2 * (size_t)n * sizeof(real_t));
    T->cap_nodes = (int32_t)(2 * (int64_t)n + 16);
    T->node = (QTNode *)xcalloc((size_t)T->cap_nodes * sizeof(QTNode));
    T->geom = (QTGeom *)xcalloc((size_t)T->cap_nodes * sizeof(QTGeom));
    T->level_start = (int32_t *)xcalloc((size_t)(max_depth + 2) * sizeof(int32_t));
}

void qt_reserve_nodes(AdaptiveQuadtree *T, int32_t need)
{
    int64_t nc;
    QTNode *nn; QTGeom *ng;
    if (need <= T->cap_nodes) return;
    nc = 2 * (int64_t)T->cap_nodes;
    if (nc < need) nc = need;
    if (nc > 0x7fffffff) nc = 0x7fffffff;
    nn = (QTNode *)xcalloc((size_t)nc * sizeof(QTNode));
    ng = (QTGeom *)xcalloc((size_t)nc * sizeof(QTGeom));
    memcpy(nn, T->node, (size_t)T->n_nodes * sizeof(QTNode));
    memcpy(ng, T->geom, (size_t)T->n_nodes * sizeof(QTGeom));
    xfree(T->node); xfree(T->geom);
    T->node = nn; T->geom = ng; T->cap_nodes = (int32_t)nc;
}

void qt_free(AdaptiveQuadtree *T)
{
    xfree(T->old_points); xfree(T->new_points); xfree(T->scratch); xfree(T->ys);
    xfree(T->node); xfree(T->geom); xfree(T->level_start);
    memset(T, 0, sizeof *T);
}

void qt_root_init(AdaptiveQuadtree *T, real_t minx, real_t maxx, real_t miny, real_t maxy)
{
    QTNode *r = &T->node[0];
    real_t half = 0.5 * ((maxx - minx > maxy - miny) ? (maxx - minx) : (maxy - miny));
    int k;
    half = (half > 0.0) ? half * (1.0 + 1e-6) : 1.0;            /* all-identical points: arbitrary cell */
    T->root_cx = 0.5 * (minx + maxx); T->root_cy = 0.5 * (miny + maxy); T->root_half = half;
    memset(r, 0, sizeof *r);
    r->size2 = (2.0 * half) * (2.0 * half);
    r->qt_start = 0; r->point_count = T->n; r->level = 0;
    for (k = 0; k < 4; ++k) r->child[k] = QT_NONE;
    r->is_leaf = (uint8_t)(T->n <= 1 || T->max_depth <= 0);
    T->geom[0].cx = T->root_cx; T->geom[0].cy = T->root_cy; T->geom[0].half = half;
    T->n_nodes = 1; T->n_levels = 1;
    T->level_start[0] = 0; T->level_start[1] = 1;
}

void qt_setup_root(AdaptiveQuadtree *T, const Embedding *Y)
{
    const vid_t n = Y->n;
    real_t minx = Y->xy[0], maxx = Y->xy[0], miny = Y->xy[1], maxy = Y->xy[1];
    vid_t i;
    assert(Y->n == T->n);
    for (i = 1; i < n; ++i) {
        const real_t x = Y->xy[2 * (size_t)i], y = Y->xy[2 * (size_t)i + 1];
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
    }
    qt_root_init(T, minx, maxx, miny, maxy);
    for (i = 0; i < n; ++i) T->old_points[i] = i;
}

void qt_finish(AdaptiveQuadtree *T, const Embedding *Y)
{
    vid_t s;
    for (s = 0; s < T->n; ++s) {
        const size_t p = (size_t)T->old_points[s];
        T->new_points[p] = s;
        T->ys[2 * (size_t)s]     = Y->xy[2 * p];
        T->ys[2 * (size_t)s + 1] = Y->xy[2 * p + 1];
    }
    T->level_start[T->n_levels] = T->n_nodes;
}
