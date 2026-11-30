#ifndef TSNE_KERNELS_H
#define TSNE_KERNELS_H

#include <math.h>
#include <string.h>
#include "types.h"
#include "csr.h"
#include "quadtree.h"

#define Z_BLOCK      1024      //stathero block konanikopoihshs Z 1024 stoixeia, stathera block= tha bgainei akribws to idio osa nhmata na balw
#define A2_EPS       1e-3      //periorismos entropias
#define B_CAP     1e300
#define QT_STACK_MAX 256       //megisto stack gia diasxush tou quadtree 

/*
https://w.geeksforgeeks.org/c/restrict-keyword-c/
The restrict keyword is a type qualifier that was introduced in the C99 standard.
 It is used to tell the compiler that a pointer is the only reference or access point to the memory it points to,
  allowing the compiler to make optimizations based on that information.
*/

//upologismos bi gia na tairiazei me to u kai upologismos pj|i
static inline int perplexity_row(const real_t *restrict W, vid_t neighours, const Params *prm,
                                 real_t *restrict p, real_t *restrict b_out) {

    real_t target, dmin, b, lo, hi, S, Ts, H, e, inv;
    int has_hi = 0, it, clamped = 0;
    vid_t j;

    //an den exei geitones tote b = 1 gia apofugh diaireshs me 0
    if (neighours <= 0) { *b_out = 1.0; return 1; }
    //an 1 geitona p = 1, gia apofugh upologismwn
    if (neighours == 1) { p[0] = 1.0; *b_out = 1.0; return 0; }

    target = log(prm->u); // epithumith entropia = log(stoxos geitonwn)
    
    //mathhmatiko orio entropias
    real_t hmax = log((real_t)neighours) - A2_EPS;
    //elegxos gia apofugh spatalhs porwn
    if (target > hmax) { target = hmax; clamped = 1; }
    
    //bres dmin
    dmin = INFINITY;
    for (j = 0; j < neighours; ++j) {
        real_t d = prm->w_is_sqdist ? W[j] : W[j] * W[j];
        p[j] = d;
        //afairontas to dmin apotrepoume to e^(bd) na ginei underflow otan b megalo
        if (d < dmin) dmin = d;
    }

    for (j = 0; j < neighours; ++j) p[j] -= dmin;         

    //dixotomish
    b = 1.0; lo = 0.0; hi = 0.0;
    for (it = 0; it < prm->bisect_max_iter; ++it) {
        S = 0.0; Ts = 0.0;
        for (j = 0; j < neighours; ++j) { e = exp(-b * p[j]); S += e; Ts += p[j] * e; }
        H = log(S) + b * Ts / S;
        //otam H ftasei konta ston stoxo break
        if (fabs(H - target) <= prm->bisect_tol) { break; }
        //an H megalo b = 0.5 * (b + anw_orio) alliws an mikro b = 0.5 * (b + katw_orio)
        if (H > target) { lo = b; b = has_hi ? 0.5 * (b + hi) : 2.0 * b; }
        else            { hi = b; has_hi = 1; b = 0.5 * (b + lo); }
        if (b > B_CAP) b = B_CAP;
    }
    
    S = 0.0;
    for (j = 0; j < neighours; ++j) { e = exp(-b * p[j]); p[j] = e; S += e; }
    inv = 1.0 / S;
    //polaplasiasmos me inv gia p_total = 1
    for (j = 0; j < neighours; ++j) p[j] *= inv;
    //eksagwgh b pou brhkame
    *b_out = b;
    return (!clamped);
}

//epeidh CSR format prwta metrame sthles pou prokeiptoun meta gemizoume me dedomena
static inline eid_t symm_row_count(const CSRMatrix *A, const CSRMatrix *B, vid_t i) {
    eid_t a = A->row_ptr[i], ae = A->row_ptr[i + 1];
    eid_t b = B->row_ptr[i], be = B->row_ptr[i + 1];
    eid_t cnt = 0;
    while (a < ae && b < be) {
        vid_t ca = A->col_idx[a], cb = B->col_idx[b];
        if (ca < cb) ++a; else if (ca > cb) ++b; else { ++a; ++b; }
        ++cnt;
    }
    //prosthesh telikou aithmou stoixeiwn pou perissepsan
    //return arithmo monadikwn sthlwn
    return cnt + (ae - a) + (be - b);
}

//praksh gia kathe grammh pinaka P = (Pc + Pc^T) / (2n)
static inline void symm_row_fill(const CSRMatrix *A, const CSRMatrix *B, vid_t i, real_t twon,
                                 eid_t o, vid_t *restrict oc, real_t *restrict ov) {

    eid_t a = A->row_ptr[i], ae = A->row_ptr[i + 1];
    eid_t b = B->row_ptr[i], be = B->row_ptr[i + 1];
    while (a < ae && b < be) {
        vid_t ca = A->col_idx[a], cb = B->col_idx[b];
        if (ca < cb)      { oc[o] = ca; ov[o] = A->val[a] / twon; ++a; }
        else if (ca > cb) { oc[o] = cb; ov[o] = B->val[b] / twon; ++b; }
        else              { oc[o] = ca; ov[o] = (A->val[a] + B->val[b]) / twon; ++a; ++b; }
        ++o;
    }
    for (; a < ae; ++a, ++o) { oc[o] = A->col_idx[a]; ov[o] = A->val[a] / twon; }
    for (; b < be; ++b, ++o) { oc[o] = B->col_idx[b]; ov[o] = B->val[b] / twon; }
}

//upologismos Fattr gia x, y akswnes
static inline void attr_row(const CSRMatrix *P, const real_t *restrict xy, vid_t i,
                            real_t *fx, real_t *fy) {

    const real_t xi = xy[2 * (size_t)i], yi = xy[2 * (size_t)i + 1];
    real_t ax = 0.0, ay = 0.0;
    eid_t e;

    //aksiopoihsh domhs CSR
    for (e = P->row_ptr[i]; e < P->row_ptr[i + 1]; ++e) {
        //geitoniko shmeio
        const size_t j = (size_t)P->col_idx[e];
        //diafora suntetagmenwn metaksy i kai j
        const real_t dx = xi - xy[2 * j], dy = yi - xy[2 * j + 1];
        //upologismos barous suanarthsh Pi|j kai apostashs
        const real_t w = P->val[e] / (1.0 + dx * dx + dy * dy);   /* p_ij * q_ij * Z */
        //upologismos sussoreushs
        ax += w * dx; 
        ay += w * dy;
    }

    *fx = ax; *fy = ay;
}

//epistrofh se poio tetarthmoria anhkei
static inline int qt_quadrant(real_t x, real_t y, real_t cx, real_t cy) {
    //an X> kentrou dinei 1 alliws 0, an Y> kentrou dinei 2 alliws 0
    return (x >= cx ? 1 : 0) | (y >= cy ? 2 : 0);
    // OR twn duo sugkrisewn
}

//moirasma shmeiwn sto 4 tetarthmoria
static inline void qt_partition_node(AdaptiveQuadtree *T, const real_t *restrict xy,
                                     int32_t id, int32_t cnt[4]) {

    const QTNode *nd = &T->node[id];
    const QTGeom *g  = &T->geom[id];
    const vid_t b = nd->qt_start, c = nd->point_count; 
    vid_t *perm = T->old_points;                       
    vid_t *scr = T->scratch;
    int32_t off[4];
    vid_t s;
    cnt[0] = cnt[1] = cnt[2] = cnt[3] = 0;
    //loop gia na broume posa shmeia anhkoun sto kathe tetarthmorio
    for (s = b; s < b + c; ++s) {
        const size_t p = (size_t)perm[s];
        ++cnt[qt_quadrant(xy[2 * p], xy[2 * p + 1], g->cx, g->cy)];
    }
    //topothethsh se nea seira, kata tetarthmorio
    off[0] = 0; off[1] = cnt[0]; off[2] = off[1] + cnt[1]; off[3] = off[2] + cnt[2];
    for (s = b; s < b + c; ++s) {
        const size_t p = (size_t)perm[s];
        const int q = qt_quadrant(xy[2 * p], xy[2 * p + 1], g->cx, g->cy);
        scr[b + off[q]++] = perm[s];
    }
    //antigrafh ston arxhko pinaka
    memcpy(perm + b, scr + b, (size_t)c * sizeof(vid_t));
}

//posa tetarthmoria einai adeia
static inline int qt_nonempty(const int32_t cnt[4]) {
    return (cnt[0] > 0) + (cnt[1] > 0) + (cnt[2] > 0) + (cnt[3] > 0);
}

//upologismos thn gewgrafikh thesh paidiou kai to dhmiourgei
static inline void qt_emit_children(AdaptiveQuadtree *T, int32_t id, const int32_t cnt[4],
                                    int32_t first_child, int max_depth) {
    QTNode *nd = &T->node[id];
    const QTGeom g = T->geom[id];
    //neo miso megethos
    const real_t h = 0.5 * g.half;
    //ksekinhma
    vid_t b = nd->qt_start; 
    //se poia thesh tha apothhkeutei o neos kombos paidi
    int32_t next = first_child;
    int q;
    //diatrexoume ta 4 tetarthmoria
    for (q = 0; q < 4; ++q) {
        //nees domes gia paidi
        QTNode ch;
        QTGeom cg;
        int k;
        //an adeio shmeiwne kai proxora
        if (cnt[q] == 0) { nd->child[q] = QT_NONE; continue; }
        memset(&ch, 0, sizeof ch);
        //megethos paidiou ginetai 1/4 goniou
        ch.size2       = nd->size2 * 0.25;
        ch.qt_start    = b;     
        ch.point_count = cnt[q]; 
        for (k = 0; k < 4; ++k) ch.child[k] = QT_NONE;
        ch.level       = (uint8_t)(nd->level + 1);
        ch.is_leaf     = (uint8_t)(cnt[q] <= 1 || ch.level >= max_depth);
        //upologismos neou kentrou
        cg.half = h;
        cg.cx = g.cx + ((q & 1) ? h : -h);
        cg.cy = g.cy + ((q & 2) ? h : -h);
        //apothhkeush stoixeiwn ston kentriko pinaka
        T->node[next] = ch;
        T->geom[next] = cg;
        nd->child[q] = next;
        ++next;
        b += cnt[q];
    }
}

//upologismos kentrou barous tetrartimoriou
static inline void qt_com_node(AdaptiveQuadtree *T, int32_t id) {
    QTNode *nd = &T->node[id];
    real_t sx = 0.0, sy = 0.0;

    //an einai fullo pairnoume suntetagmenes shmeiwn kai tis prosthetoume sx, sy
    //gia na broume meson oro
    if (nd->is_leaf) {
        vid_t s;
        for (s = nd->qt_start; s < nd->qt_start + nd->point_count; ++s) { 
            sx += T->ys[2 * (size_t)s]; sy += T->ys[2 * (size_t)s + 1];
        }
    } else {
        int q;
        for (q = 0; q < 4; ++q) {
            const int32_t c = nd->child[q];
            //an exei paidi upologizoume point_count * kentro barous (maza * thesh)
            if (c != QT_NONE) {
                const real_t m = (real_t)T->node[c].point_count; 
                sx += m * T->node[c].node_x; sy += m * T->node[c].node_y;
            }
        }
    }
    //diairesh athroismatos me arithmo shmeiwn
    nd->node_x = sx / (real_t)nd->point_count; 
    nd->node_y = sy / (real_t)nd->point_count; 
}

//upologismos F se shmeio r apo ollo to dentro
static inline void bh_walk_slot(const AdaptiveQuadtree *T, vid_t r, real_t th2,
                                real_t *rx, real_t *ry, real_t *zp,
                                long long *nvis, long long *nleaf) {

    const QTNode *node = T->node;
    const real_t *ys = T->ys;
    const real_t xi = ys[2 * (size_t)r], yi = ys[2 * (size_t)r + 1];
    int32_t stack[QT_STACK_MAX];
    int sp = 0;
    real_t fx = 0.0, fy = 0.0, z = 0.0;
    long long nv = 0, nl = 0;
    //sthn stoiba kombos 0
    stack[sp++] = 0;
    /*
    Diasxhsh me while loop gia apofugh anadromhs dioti kathe anadromh anagazei
    epeksergasth neo stack frame kai kaleitai ekatommuria fores ara while loop
    pio grhgoro
    */
    while (sp > 0) {
        const QTNode *nd = &node[stack[--sp]];
        ++nv;
        
        //bebaiwsh oti to shmeio mas den einai sto tetragwno
        //an anhkei den ginetai na antikatasthsoume to tetragwno me to kentro mazas t
        if (!(nd->qt_start <= r && r < nd->qt_start + nd->point_count)) {
            //upologismos d2 = apostash shmeiou kai kantrou teytagwnou
            const real_t dx = xi - nd->node_x, dy = yi - nd->node_y;
            const real_t d2 = dx * dx + dy * dy;

            /* ekshswsh 9 paper
            We use the condition proposed by Barnes and Hut (1986) 
            to decide whether a cell 
            may be used as a “summary” for all points in that cell.
            */

            if (nd->size2 < th2 * d2) {
                //upologizoume dunamh xrhsimopoiontas kentro mazas kai thn maza tou kombou                      
                const real_t q = 1.0 / (1.0 + d2);
                real_t w = (real_t)nd->point_count * q;
                z += w;
                w *= q;
                fx += w * dx; fy += w * dy;
                continue;
            }
        }
        //an einai fulo kai konta (den ginetai prosegish)
        if (nd->is_leaf) {
            vid_t s;
            ++nl;
            //upologizoume gia kathe shmeio F kai susoreuoume ta fx kai fy total
            for (s = nd->qt_start; s < nd->qt_start + nd->point_count; ++s) { /* Διόρθωση[cite: 3] */
                real_t dx, dy, q, w;
                if (s == r) continue;
                dx = xi - ys[2 * (size_t)s]; dy = yi - ys[2 * (size_t)s + 1];
                q = 1.0 / (1.0 + dx * dx + dy * dy);
                z += q;
                w = q * q;
                fx += w * dx; fy += w * dy;
            }
        } else {
            int c;
            //an den einia fulo tote bazoume ta paidia sthn stoiba gia eksetash meta
            for (c = 3; c >= 0; --c)                         
                if (nd->child[c] != QT_NONE) stack[sp++] = nd->child[c];
        }
    }
    //epistrofh sunolwn
    *rx = fx; *ry = fy; *zp = z;
    *nvis += nv; *nleaf += nl;
}

//O(n^2) lush
static inline void direct_point(const real_t *restrict xy, vid_t n, vid_t i,
                                real_t *rx, real_t *ry, real_t *zp)
{
    const real_t xi = xy[2 * (size_t)i], yi = xy[2 * (size_t)i + 1];
    real_t fx = 0.0, fy = 0.0, z = 0.0;
    vid_t j;
    for (j = 0; j < n; ++j) {
        real_t dx, dy, q, w;
        if (j == i) continue;
        dx = xi - xy[2 * (size_t)j]; dy = yi - xy[2 * (size_t)j + 1];
        q = 1.0 / (1.0 + dx * dx + dy * dy);
        z += q;
        w = q * q;
        fx += w * dx; fy += w * dy;
    }
    *rx = fx; *ry = fy; *zp = z;
}

//posa block 1024 stoixeiwn xreiazomaste gia na kalupsoume n shmeia
static inline vid_t z_nblocks(vid_t n) { return (vid_t)(((eid_t)n + Z_BLOCK - 1) / Z_BLOCK); }

//athroismos stoixeiwn pinaka a sto block b
static inline real_t z_block_sum(const real_t *a, vid_t n, vid_t b) {
    const eid_t lo = (eid_t)b * Z_BLOCK;
    eid_t hi = lo + Z_BLOCK, i;
    real_t s = 0.0;
    if (hi > n) hi = n;
    for (i = lo; i < hi; ++i) s += a[i];
    return s;
}

//diatrexei ola ta block tou a kai apothhkeuei athroisma sto tot
static inline real_t z_reduce_seq(const real_t *a, vid_t n) {
    real_t tot = 0.0;
    vid_t b, nb = z_nblocks(n);
    for (b = 0; b < nb; ++b) tot += z_block_sum(a, n, b);
    return tot;
}

//sundiasmos f_attr kai f_repulse gia na paraxthei h klish
static inline void grad_range(const real_t *restrict f_attr, const real_t *restrict rep_raw, real_t Z,
                              eid_t lo, eid_t hi, real_t *restrict f_rep, real_t *restrict grad)
{
    eid_t k;
    for (k = lo; k < hi; ++k) {
        const real_t fr = (Z > 0.0) ? rep_raw[k] / Z : 0.0;
        f_rep[k] = fr;
        grad[k]  = 4.0 * (f_attr[k] - fr);
    }
}

#endif