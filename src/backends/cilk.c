#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ext.h"
#include "kernels_ext.h"
#include "mem.h"
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>

extern int __cilkrts_internal_set_nworkers(unsigned);

static int g_nw = 1, g_sched = 1, g_chunk_rows = 64, g_chunk_pts = 64;
static int32_t g_big = 16384;

//bohhthitikes sunarthseis gia na mhdenizzzoun kai na prosthetoun akeraious
static void zero_ll(void *v) { *(long long *)v = 0; }
static void add_ll(void *l, void *r) { *(long long *)l += *(long long *)r; }
static void zero_i(void *v) { *(int *)v = 0; }
static void add_i(void *l, void *r) { *(int *)l += *(int *)r; }
static void zero_d(void *v) { *(double *)v = 0.0; }
static void add_d(void *l, void *r) { *(double *)l += *(double *)r; }

const char *backend_name(void) { return "cilk"; }
//blepei posous workers exei ksekinhsei to runtime tou Cilk
void backend_init(int nthreads) {
    const unsigned have = __cilkrts_get_nworkers();
    unsigned want = nthreads < 1 ? 1u : (unsigned)nthreads;
    if (want > have) {
        fprintf(stderr, "cilk: runtime started with %u workers, %u requested -> using %u. "
                        "Relaunch with CILK_NWORKERS=%u to use more.\n", have, want, have, want);
        want = have;
    } else if (want < have) {
        __cilkrts_internal_set_nworkers(want);
    }
    g_nw = (int)want;
}
void backend_shutdown(void) {}
//apothikeuei tis rythmiseis ekteleshs
void backend_configure(const Params *prm) {
    g_sched = prm->sched_kind; g_chunk_rows = prm->chunk_rows; g_chunk_pts = prm->chunk_pts;
    g_big = prm->qt_big_node > 0 ? prm->qt_big_node : 16384;
}

//posa stoixeia tha pairnei kathe chunk
static eid_t chunk_for(eid_t n, int chunk){
    //isa se olous
    if (g_sched == 0) { const eid_t c = (n + g_nw - 1) / g_nw; return c < 1 ? 1 : c; }
    //alliws chunk o kathenas forto
    return chunk < 1 ? 1 : (eid_t)chunk;
}

#define COPY_CH ((size_t)1 << 20)
//antigrafei mnhmh se parallhla kommatia 1MB
static void par_copy(void *dst, const void *src, size_t bytes) {
    const eid_t nch = (eid_t)((bytes + COPY_CH - 1) / COPY_CH);
    #pragma cilk grainsize 1
    cilk_for (eid_t c = 0; c < nch; ++c) {
        const size_t o = (size_t)c * COPY_CH, len = (bytes - o < COPY_CH) ? bytes - o : COPY_CH;
        memcpy((char *)dst + o, (const char *)src + o, len);
    }
}

//inclusive prefix sum parallhla
static void scan_incl_eid(eid_t *a, eid_t n) {
    const int nb = g_nw;
    eid_t i;
    //an mikro to seiriaka
    if (n < 16384 || nb == 1) { for (i = 1; i < n; ++i) a[i] += a[i - 1]; return; }
    {
        eid_t *off = (eid_t *)calloc((size_t)nb + 1, sizeof(eid_t));
        //den spaei to b se mikrotera kommatia kai mporoume na exoume work stealing
        #pragma cilk grainsize 1
        cilk_for (int b = 0; b < nb; ++b) {
            const eid_t lo = n * b / nb, hi = n * (b + 1) / nb;
            eid_t k;
            for (k = lo + 1; k < hi; ++k) a[k] += a[k - 1];
            off[b + 1] = (hi > lo) ? a[hi - 1] : 0;
        }
        for (int b = 0; b < nb; ++b) off[b + 1] += off[b];
        #pragma cilk grainsize 1
        cilk_for (int b = 0; b < nb; ++b) {
            const eid_t lo = n * b / nb, hi = n * (b + 1) / nb;
            eid_t k;
            for (k = lo; k < hi; ++k) a[k] += off[b];
        }
        free(off);
    }
}

//upologizei to synoliko Z se block parallhla kai meta prosthetei ta merika athroismata seiriaka
static real_t z_reduce_cilk(const real_t *a, vid_t n) {
    const vid_t nb = z_nblocks(n);
    real_t *part = (real_t *)malloc(((size_t)nb + 1) * sizeof(real_t)), tot = 0.0;
    vid_t b;
    /*
    OpenCilk den tha spasei enan broxo se mikrotera kommatia
    otan exoun meinei <= 8 epanalhpseis,
    opote 8 blocks ektelountai synexomena apo ton idio worker me ena spawn/steal
    */
    #pragma cilk grainsize 8
    cilk_for (vid_t k = 0; k < nb; ++k) part[k] = z_block_sum(a, n, k);
    for (b = 0; b < nb; ++b) tot += part[b];
    free(part);
    return tot;
}

//kanei anastrofh pinaka CSR
static void cilk_transpose(const CSRMatrix *A, CSRMatrix *AT) {
    const vid_t nr = A->n_rows, nc = A->n_cols;
    const int B = g_nw;
    const vid_t CCH = 4096;
    const eid_t nchunks = ((eid_t)nc + CCH - 1) / CCH;
    vid_t *cnt = (vid_t *)xmalloc((size_t)B * (size_t)nc * sizeof(vid_t));
    vid_t *rb = (vid_t *)malloc(((size_t)B + 1) * sizeof(vid_t));
    int b;

    csr_alloc(AT, nc, nr, A->nnz);
    rb[0] = 0; rb[B] = nr;
    //oria grammwn me binary search wste kathe block na exei idio nnz
    for (b = 1; b < B; ++b) {
        const eid_t target = A->nnz * b / B;
        vid_t lo = rb[b - 1], hi = nr;
        while (lo < hi) { const vid_t mid = lo + (hi - lo) / 2; if (A->row_ptr[mid] < target) lo = mid + 1; else hi = mid; }
        rb[b] = lo;
    }
    #pragma cilk grainsize 1
    //parallhla posa stoixeia paei se kathe sthlh ana block
    cilk_for (int k = 0; k < B; ++k) {
        vid_t *c = cnt + (size_t)k * nc, i; eid_t e;
        memset(c, 0, (size_t)nc * sizeof(vid_t));
        for (i = rb[k]; i < rb[k + 1]; ++i)
            for (e = A->row_ptr[i]; e < A->row_ptr[i + 1]; ++e) c[A->col_idx[e]]++;
    }
    #pragma cilk grainsize 1
    //ftiaxnei row_ptr tou A^T
    cilk_for (eid_t cb = 0; cb < nchunks; ++cb) {
        const vid_t lo = (vid_t)(cb * CCH), hi = (lo + CCH < nc) ? lo + CCH : nc;
        int bb; vid_t j;
        for (bb = 0; bb < B; ++bb) {
            vid_t *c = cnt + (size_t)bb * nc;
            for (j = lo; j < hi; ++j) { const vid_t v = c[j]; c[j] = (vid_t)AT->row_ptr[j + 1]; AT->row_ptr[j + 1] += v; }
        }
    }
    scan_incl_eid(AT->row_ptr + 1, nc);
    #pragma cilk grainsize 1
    //opothetei parallhla ta stoixeia stis telikes tous theseis
    cilk_for (int k = 0; k < B; ++k) {
        vid_t *c = cnt + (size_t)k * nc, i; eid_t e;
        for (i = rb[k]; i < rb[k + 1]; ++i)
            for (e = A->row_ptr[i]; e < A->row_ptr[i + 1]; ++e) {
                const vid_t j = A->col_idx[e];
                const eid_t pos = AT->row_ptr[j] + c[j]++;
                AT->col_idx[pos] = i; AT->val[pos] = A->val[e];
            }
    }
    xfree(cnt); free(rb);
}

////////////////////////STEP 1
//upologismos pinaka pinathothtwn
void step1_compute_P(const CSRMatrix *W, const Params *prm, real_t *beta, CSRMatrix *P, PhaseTimers *T) {
    const vid_t n = W->n_rows;
    const real_t twon = 2.0 * (real_t)n;
    CSRMatrix Pc, PT;
    int cilk_reducer(zero_i, add_i) unconv = 0;
    eid_t nnz;

    TIMER_START(bis);
    csr_alloc(&Pc, n, n, W->nnz);
    par_copy(Pc.row_ptr, W->row_ptr, ((size_t)n + 1) * sizeof(eid_t));
    par_copy(Pc.col_idx, W->col_idx, (size_t)W->nnz * sizeof(vid_t));
    {
        const eid_t ch = chunk_for(n, g_chunk_rows), nch = ((eid_t)n + ch - 1) / ch;
        #pragma cilk grainsize 1
        //trexei parallhla to perplexity_row ana seira grammon, metrontas poses den sygklinan
        cilk_for (eid_t k = 0; k < nch; ++k) {
            const eid_t lo = k * ch, hi = (lo + ch < n) ? lo + ch : n;
            eid_t i; int u = 0;
            for (i = lo; i < hi; ++i) {
                const eid_t s = W->row_ptr[i];
                if (!perplexity_row_ref(W->val + s, (vid_t)(W->row_ptr[i + 1] - s), prm, Pc.val + s, &beta[i])) ++u;
            }
            unconv += u;
        }
    }
    T->bisect_unconverged = unconv;
    TIMER_STOP(T, PH_P_BISECT, bis);

    TIMER_START(sym);
    cilk_transpose(&Pc, &PT);
    csr_alloc(P, n, n, 0);
    {
        const eid_t ch = chunk_for(n, g_chunk_rows), nch = ((eid_t)n + ch - 1) / ch;
        #pragma cilk grainsize 1
        //metraei posa stoixeia tha exei kathe symmetrikh seira
        cilk_for (eid_t k = 0; k < nch; ++k) {
            const eid_t lo = k * ch, hi = (lo + ch < n) ? lo + ch : n; eid_t i;
            for (i = lo; i < hi; ++i) P->row_ptr[i + 1] = symm_row_count(&Pc, &PT, (vid_t)i);
        }
        scan_incl_eid(P->row_ptr + 1, n);
        nnz = P->row_ptr[n];
        csr_resize_nnz(P, nnz);
        #pragma cilk grainsize 1
        //emizei parallhla to P
        cilk_for (eid_t k = 0; k < nch; ++k) {
            const eid_t lo = k * ch, hi = (lo + ch < n) ? lo + ch : n; eid_t i;
            for (i = lo; i < hi; ++i) symm_row_fill(&Pc, &PT, (vid_t)i, twon, P->row_ptr[i], P->col_idx, P->val);
        }
    }
    TIMER_STOP(T, PH_P_SYMM, sym);
    csr_free(&Pc); csr_free(&PT);
}

///////////////////////STEP 2
//trexei parallhla ana chunk grammon to attr_row gia na brei f_attr metaxu ton shmeiwn
void step2_attraction(const CSRMatrix *P, const Embedding *Y, real_t *f_attr, PhaseTimers *T){

    const vid_t n = P->n_rows;
    const eid_t ch = chunk_for(n, g_chunk_rows), nch = ((eid_t)n + ch - 1) / ch;
    TIMER_START(att);
    #pragma cilk grainsize 1
    cilk_for (eid_t k = 0; k < nch; ++k) {
        const eid_t lo = k * ch, hi = (lo + ch < n) ? lo + ch : n; eid_t i;
        for (i = lo; i < hi; ++i) attr_row(P, Y->xy, (vid_t)i, &f_attr[2 * (size_t)i], &f_attr[2 * (size_t)i + 1]);
    }
    TIMER_STOP(T, PH_ATTR, att);
}

///////////////////STEP 3
typedef struct { vid_t *perm, *scr; const real_t *xy; int max_depth; vid_t big; } RecCtx;
#define PBLK 8192          //block size
#define SPAWN_GRAIN 128    //megethos upodentrou pou trexei seiriaka

//metraei posa shmeia peftoun se kathe tetartimorio, briskei offsets, ta taksinomei kai bazei sto perm
static void part_serial(const RecCtx *R, vid_t b, vid_t c, real_t cx, real_t cy, int32_t cnt[4]) {
    int32_t off[4]; vid_t s;
    cnt[0] = cnt[1] = cnt[2] = cnt[3] = 0;
    for (s = b; s < b + c; ++s) {
        const size_t p = (size_t)R->perm[s];
        ++cnt[qt_quadrant(R->xy[2 * p], R->xy[2 * p + 1], cx, cy)];
    }
    off[0] = 0; off[1] = cnt[0]; off[2] = off[1] + cnt[1]; off[3] = off[2] + cnt[2];
    for (s = b; s < b + c; ++s) {
        const size_t p = (size_t)R->perm[s];
        R->scr[b + off[qt_quadrant(R->xy[2 * p], R->xy[2 * p + 1], cx, cy)]++] = R->perm[s];
    }
    memcpy(R->perm + b, R->scr + b, (size_t)c * sizeof(vid_t));
}
//part_serial aplws parallhla
static void part_parallel(const RecCtx *R, vid_t b, vid_t c, real_t cx, real_t cy, int32_t cnt[4]) {
    const vid_t nb = (vid_t)(((eid_t)c + PBLK - 1) / PBLK);
    int32_t *h = (int32_t *)malloc((size_t)nb * 8 * sizeof(int32_t));
    int32_t run = 0; int q;
    #pragma cilk grainsize 1
    cilk_for (vid_t k = 0; k < nb; ++k) {
        const vid_t lo = b + k * PBLK, hi = (lo + PBLK < b + c) ? lo + PBLK : b + c;
        int32_t *hk = h + (size_t)k * 8; vid_t s;
        hk[0] = hk[1] = hk[2] = hk[3] = 0;
        for (s = lo; s < hi; ++s) {
            const size_t p = (size_t)R->perm[s];
            ++hk[qt_quadrant(R->xy[2 * p], R->xy[2 * p + 1], cx, cy)];
        }
    }
    for (q = 0; q < 4; ++q) {                                  /* offsets in (quadrant, block) order == stable */
        vid_t k;
        cnt[q] = 0;
        for (k = 0; k < nb; ++k) { int32_t *hk = h + (size_t)k * 8; hk[4 + q] = run; run += hk[q]; cnt[q] += hk[q]; }
    }
    #pragma cilk grainsize 1
    cilk_for (vid_t k = 0; k < nb; ++k) {
        const vid_t lo = b + k * PBLK, hi = (lo + PBLK < b + c) ? lo + PBLK : b + c;
        int32_t *hk = h + (size_t)k * 8; vid_t s;
        for (s = lo; s < hi; ++s) {
            const size_t p = (size_t)R->perm[s];
            R->scr[b + hk[4 + qt_quadrant(R->xy[2 * p], R->xy[2 * p + 1], cx, cy)]++] = R->perm[s];
        }
    }
    #pragma cilk grainsize 1
    cilk_for (vid_t k = 0; k < nb; ++k) {
        const vid_t lo = b + k * PBLK, hi = (lo + PBLK < b + c) ? lo + PBLK : b + c;
        memcpy(R->perm + lo, R->scr + lo, (size_t)(hi - lo) * sizeof(vid_t));
    }
    free(h);
}

//anadromikh diairesh dentrou
static void partition_rec(const RecCtx *R, vid_t b, vid_t c, real_t cx, real_t cy, real_t half, int level) {
    int32_t cnt[4]; real_t h; vid_t cb; int q;
    //Stamataei an c <= 1 h level >= max_depth
    if (c <= 1 || level >= R->max_depth) return;
    //an megalo parallhla elliws seiriaka              
    if (c > R->big) part_parallel(R, b, c, cx, cy, cnt); else part_serial(R, b, c, cx, cy, cnt);
    h = 0.5 * half;
    cb = b;
    //gia kathe ena apo 4 tetarthmoria upologizei neo kentro
    for (q = 0; q < 4; ++q) {
        const real_t ccx = cx + ((q & 1) ? h : -h), ccy = cy + ((q & 2) ? h : -h);
        if (cnt[q] == 0) continue;
        /*
        https://www.opencilk.org/doc/reference/glossary/cilk-spawn/
        A keyword in the Cilk language that indicates that the named 
        subroutine can execute independently and in parallel with the caller
        */
        //cilk_spawn mono otan cnt[q] >= SPAWN_GRAIN alliws kanonika
        if (cnt[q] >= SPAWN_GRAIN) cilk_spawn partition_rec(R, cb, cnt[q], ccx, ccy, h, level + 1);
        else partition_rec(R, cb, cnt[q], ccx, ccy, h, level + 1);
        cb += cnt[q];
    }
    //exoun oloklhrwthei oloi oi anadromikoi diamerismoi twn tetartimoriwn
    cilk_sync;
}

//briskei posa einai se kathe tetartimorio me binary search
static void count_sorted(const AdaptiveQuadtree *T, int32_t id, int32_t cnt[4]) {
    const QTNode *nd = &T->node[id];
    const QTGeom *g = &T->geom[id];
    const vid_t b = nd->qt_start, e = b + nd->point_count;
    vid_t bound[4];
    int q;
    bound[0] = b;
    for (q = 1; q < 4; ++q) {
        vid_t lo = bound[q - 1], hi = e;
        while (lo < hi) {
            const vid_t mid = lo + (hi - lo) / 2;
            if (qt_quadrant(T->ys[2 * (size_t)mid], T->ys[2 * (size_t)mid + 1], g->cx, g->cy) >= q) hi = mid; else lo = mid + 1;
        }
        bound[q] = lo;
    }
    cnt[0] = bound[1] - bound[0]; cnt[1] = bound[2] - bound[1]; cnt[2] = bound[3] - bound[2]; cnt[3] = e - bound[3];
}
//xtisimo dentrou
void step3a_build_tree(const Embedding *Y, const Params *prm, AdaptiveQuadtree *Tr, PhaseTimers *T) {
    const vid_t n = Y->n;
    const eid_t NB = 65536, nblk = ((eid_t)n + NB - 1) / NB;
    real_t *mm = (real_t *)malloc((size_t)nblk * 4 * sizeof(real_t));
    real_t minx, maxx, miny, maxy;
    int32_t *cnt; eid_t *cs;
    RecCtx R;
    int L;
    (void)prm;

    TIMER_START(bld);
    #pragma cilk grainsize 1
    //bounding box minx, maxx, miny, maxy ana block
    cilk_for (eid_t k = 0; k < nblk; ++k) {
        const vid_t lo = (vid_t)(k * NB), hi = (lo + NB < n) ? (vid_t)(lo + NB) : n;
        real_t *m = mm + (size_t)k * 4; vid_t i;
        m[0] = m[1] = Y->xy[2 * (size_t)lo]; m[2] = m[3] = Y->xy[2 * (size_t)lo + 1];
        for (i = lo; i < hi; ++i) {
            const real_t x = Y->xy[2 * (size_t)i], y = Y->xy[2 * (size_t)i + 1];
            if (x < m[0]) m[0] = x;
            if (x > m[1]) m[1] = x;
            if (y < m[2]) m[2] = y;
            if (y > m[3]) m[3] = y;
            Tr->old_points[i] = i;
        }
    }
    minx = mm[0]; maxx = mm[1]; miny = mm[2]; maxy = mm[3];
    //enwnei ta min/max
    for (eid_t k = 1; k < nblk; ++k) {
        const real_t *m = mm + (size_t)k * 4;
        if (m[0] < minx) minx = m[0];
        if (m[1] > maxx) maxx = m[1];
        if (m[2] < miny) miny = m[2];
        if (m[3] > maxy) maxy = m[3];
    }
    free(mm);
    qt_root_init(Tr, minx, maxx, miny, maxy);

    R.perm = Tr->old_points; R.scr = Tr->scratch; R.xy = Y->xy; R.max_depth = Tr->max_depth; R.big = g_big;
    partition_rec(&R, 0, n, Tr->geom[0].cx, Tr->geom[0].cy, Tr->geom[0].half, 0);   /* recursive cilk_spawn */

    /*
    kathe epanalhpsh tou broxou kanei poly grhgorh, apli douleia , 
    opote theloume na omadopoiountai 
    2048 epanalhpseis mazi gia na mh xanetai xronos se spawn/steal
    */
    #pragma cilk grainsize 2048
    //ta shmeia taksinomhmena me th seira tou dentrou
    cilk_for (vid_t s = 0; s < n; ++s) {
        const size_t p = (size_t)Tr->old_points[s];
        Tr->new_points[p] = s;
        Tr->ys[2 * (size_t)s] = Y->xy[2 * p];
        Tr->ys[2 * (size_t)s + 1] = Y->xy[2 * p + 1];
    }

    cnt = (int32_t *)xmalloc(4 * (size_t)n * sizeof(int32_t));
    cs = (eid_t *)xmalloc(((size_t)n + 1) * sizeof(eid_t));
    //epipedo epipedo ftiakse to dentro
    for (L = 0; L < Tr->max_depth; ++L) {
        const int32_t f0 = Tr->level_start[L], nf = Tr->level_start[L + 1] - f0;
        const int32_t base = Tr->n_nodes;
        eid_t total;
        #pragma cilk grainsize 256
        cilk_for (int32_t f = 0; f < nf; ++f) {
            if (Tr->node[f0 + f].is_leaf) cs[f] = 0;
            else { count_sorted(Tr, f0 + f, cnt + 4 * (size_t)f); cs[f] = qt_nonempty(cnt + 4 * (size_t)f); }
        }
        scan_incl_eid(cs, nf);
        total = nf > 0 ? cs[nf - 1] : 0;
        if (total == 0) break;
        qt_reserve_nodes(Tr, base + (int32_t)total);
        #pragma cilk grainsize 256
        cilk_for (int32_t f = 0; f < nf; ++f)
            if (!Tr->node[f0 + f].is_leaf) {
                const int32_t ne = qt_nonempty(cnt + 4 * (size_t)f);
                qt_emit_children(Tr, f0 + f, cnt + 4 * (size_t)f, base + (int32_t)(cs[f] - ne), Tr->max_depth);
            }
        Tr->n_nodes += (int32_t)total;
        Tr->n_levels = L + 2;
        Tr->level_start[L + 2] = Tr->n_nodes;
    }
    Tr->level_start[Tr->n_levels] = Tr->n_nodes;
    xfree(cnt); xfree(cs);
    T->qt_levels = Tr->n_levels;
    TIMER_STOP(T, PH_QT_BUILD, bld);
}

/////////////////////////////////////STEP 3B
#define COM_GRAIN 512
//anadromh dentrou
static void com_rec(AdaptiveQuadtree *T, int32_t id) {
    QTNode *nd = &T->node[id];
    if (!nd->is_leaf) {
        int q;
        for (q = 0; q < 4; ++q) {
            const int32_t c = nd->child[q];
            if (c == QT_NONE) continue;
            if (T->node[c].point_count > COM_GRAIN) cilk_spawn com_rec(T, c);
            else com_rec(T, c);
        }
        cilk_sync;
    }
    //sendesmos kentrou barous paidiwn
    qt_com_node(T, id);
}
//xronometro kai kalese com_rec apo riza
void step3b_centers_of_mass(AdaptiveQuadtree *Tr, PhaseTimers *T) {
    TIMER_START(com);
    com_rec(Tr, 0);
    TIMER_STOP(T, PH_QT_COM, com);
}

///////////////////////////STEP 3C
//upologismos F se shmeio r apo ollo to dentro
void step3c_bh_walk(const AdaptiveQuadtree *Tr, const Params *prm,
                    real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T) {
    const real_t th2 = prm->th * prm->th;
    const vid_t n = Tr->n;
    const eid_t ch = chunk_for(n, g_chunk_pts), nch = ((eid_t)n + ch - 1) / ch;
    long long cilk_reducer(zero_ll, add_ll) nv = 0;
    long long cilk_reducer(zero_ll, add_ll) nl = 0;
    double cilk_reducer(zero_d, add_d) zr = 0.0;
    const int use_red = tsne_opt_z_reducer;

    TIMER_START(walk);
    #pragma cilk grainsize 1
    cilk_for (eid_t k = 0; k < nch; ++k) {
        const eid_t lo = k * ch, hi = (lo + ch < n) ? lo + ch : n;
        long long a = 0, b = 0; double zl = 0.0; eid_t s;
        for (s = lo; s < hi; ++s) {
            const size_t i = (size_t)Tr->old_points[s];
            bh_walk_slot(Tr, (vid_t)s, th2, &rep_raw[2 * i], &rep_raw[2 * i + 1], &z_part[i], &a, &b);
            zl += z_part[i];
        }
        nv += a; nl += b;
        if (use_red) zr += zl;
    }
    *Z = use_red ? (real_t)zr : z_reduce_cilk(z_part, n);
    T->bh_nodes_visited = nv; T->bh_leaf_pairs = nl;
    TIMER_STOP(T, PH_BH_WALK, walk);
}

//////////////////////STEP 4
//telikos upologismos gradient
void step4_gradient(const real_t *f_attr, const real_t *rep_raw, real_t Z, vid_t n,
                    real_t *f_rep, real_t *grad, PhaseTimers *T) {
    const eid_t N = 2 * (eid_t)n, CH = 8192, nch = (N + CH - 1) / CH;
    TIMER_START(grd);
    //omadopoiei mexri 4 chunks mazi otan ftasei sto katw orio tou grain, 
    //meionontas to kostos spawn/steal
    #pragma cilk grainsize 4
    cilk_for (eid_t c = 0; c < nch; ++c) {
        const eid_t lo = c * CH, hi = (lo + CH < N) ? lo + CH : N;
        grad_range(f_attr, rep_raw, Z, lo, hi, f_rep, grad);
    }
    TIMER_STOP(T, PH_GRAD, grd);
}

//O(n^2) lush
void direct_repulsion(const Embedding *Y, real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T)
{
    const vid_t n = Y->n;
    TIMER_START(dir);
    #pragma cilk grainsize 16
    cilk_for (vid_t i = 0; i < n; ++i)
        direct_point(Y->xy, n, i, &rep_raw[2 * (size_t)i], &rep_raw[2 * (size_t)i + 1], &z_part[i]);
    *Z = z_reduce_cilk(z_part, n);
    TIMER_STOP(T, PH_DIRECT_REP, dir);
}