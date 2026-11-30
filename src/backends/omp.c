#include <omp.h>
#include <stdlib.h>
#include <string.h>
#include "backend.h"
#include "kernels_ext.h"
#include "mem.h"
#include "ext.h"

//DES GIA META AN CHUNK ROWS KAI CHUNK POINTS KAI G BIG EINAI KALA
static int g_nthreads = 1, g_sched = 1, g_chunk_rows = 64, g_chunk_pts = 64, g_big = 16384;

const char *backend_name(void) { return "omp"; }
void backend_init(int nthreads) {
    //an dwthei arithmos tread mikroteros 1 diorthwse to se 1
    g_nthreads = nthreads < 1 ? 1 : nthreads;
    //apeneropoihsh dunamikhs prosarmoghs nhmatwn
    omp_set_dynamic(0);
    //these threads se g_threads
    omp_set_num_threads(g_nthreads);
}

void backend_shutdown(void) {}
//enhmerwsh katholikwn metablhtwn apo to prm
void backend_configure(const Params *prm) {
    g_sched = prm->sched_kind; g_chunk_rows = prm->chunk_rows; g_chunk_pts = prm->chunk_pts;
    g_big = prm->qt_big_node > 0 ? prm->qt_big_node : 16384;
}

/* Sets the ICV consumed by the next schedule(runtime) loop. */
static void set_sched(int chunk) {
    //an g_schedd == 0 omp_sched_static, an 2 omp_sched_guided, an 1 omp_sched_dynamic
    const omp_sched_t k = g_sched == 0 ? omp_sched_static : g_sched == 2 ? omp_sched_guided : omp_sched_dynamic;
    /*
    This routine sets the schedule type that is applied when
     the loop directive specifies a runtime schedule.
    */
    //bale chunck oso einai an <= 0 bale 1
    omp_set_schedule(k, g_sched == 0 ? 0 : (chunk > 0 ? chunk : 1));
}

//parallhlh antigrafh mnhmhs
static void par_copy(void *dst, const void *src, size_t bytes) {
    //megethos kathe kommatiou 1 Mib 1.048.576 bytes
    const size_t CH = (size_t)1 << 20;
    //posa kommatia 1Mib xreiazontai gia ta bytes
    const long bytes_num = (long)((bytes + CH - 1) / CH);
    long c;
    //moirasmos isotima/statika sta nhmata gia parallhlh antigrafh
    //static giati idio megethos douleias kai topikopoihsh mnhmhs
    #pragma omp parallel for schedule(static)
    for (c = 0; c < bytes_num; ++c) {
        const size_t lo = (size_t)c * CH, len = (bytes - lo < CH) ? bytes - lo : CH;
        memcpy((char *)dst + lo, (const char *)src + lo, len);
    }
}

//upologismos inclusive prefix sum
static void scan_incl_eid(eid_t *a, eid_t n) {
    //max threads pou uposthrizei to OpenMP()
    const int threads = omp_get_max_threads();
    eid_t i; int b;
    //an pinakas mikros h exoume 1 nhma seiriako athroisma
    if (n < 16384 || threads == 1) { for (i = 1; i < n; ++i) a[i] += a[i - 1]; return; }
    {
        //bothhtikos pinakas arxikopoihmenos me mhdenika
        eid_t *off = (eid_t *)calloc((size_t)threads + 1, sizeof(eid_t));
        //megethos chunk 1 kathe nhmatos
        #pragma omp parallel for schedule(static, 1)
        for (b = 0; b < threads; ++b) {
            //diasthma stoixeiwn pou anhkoun sto block b
            const eid_t lo = n * b / threads, hi = n * (b + 1) / threads;
            eid_t k;
            for (k = lo + 1; k < hi; ++k) a[k] += a[k - 1];
            //sunoliko athroisma tou block
            off[b + 1] = (hi > lo) ? a[hi - 1] : 0;
        }
        //sunoloiko athroisma twn block
        for (b = 0; b < threads; ++b) off[b + 1] += off[b];
        #pragma omp parallel for schedule(static, 1)
        for (b = 0; b < threads; ++b) {
            const eid_t lo = n * b / threads, hi = n * (b + 1) / threads;
            eid_t k;
            for (k = lo; k < hi; ++k) a[k] += off[b];
        }
        free(off);
    }
}

//athroisma stoixeiwn pinaka a mhkous n parallhla
static real_t z_reduce_omp(const real_t *a, vid_t n) {

    const vid_t nb = z_nblocks(n);
    //desmeush kai arxikopoihsh arxikou pinaka
    real_t *part = (real_t *)malloc(((size_t)nb + 1) * sizeof(real_t)), tot = 0.0;
    vid_t b;

    #pragma omp parallel for schedule(static)
    for (b = 0; b < nb; ++b) part[b] = z_block_sum(a, n, b);
    for (b = 0; b < nb; ++b) tot += part[b];
    free(part);
    return tot;
}

//dhmiourgeia A^T
static void omp_transpose(const CSRMatrix *A, CSRMatrix *AT) {

    const vid_t nr = A->n_rows, nc = A->n_cols;
    const int B = omp_get_max_threads();
    //megethos chunk sthlwn
    const vid_t CCH = 4096;
    //posa chunk sthlwn xreiazontai gia na kalufthoun oles oi sthles
    const vid_t nchunks = (vid_t)(((eid_t)nc + CCH - 1) / CCH);
    //cnt = B × nc
    vid_t *cnt = (vid_t *)xmalloc((size_t)B * (size_t)nc * sizeof(vid_t));
    //row boundaries
    vid_t *rb = (vid_t *)malloc(((size_t)B + 1) * sizeof(vid_t));
    int b; vid_t cb;

    //desmeush mnhmhs gia A^T
    csr_alloc(AT, nc, nr, A->nnz);
    rb[0] = 0; rb[B] = nr;
    //oria grammwn wste kathe block na exei ton iso arithmo nnz
    for (b = 1; b < B; ++b) {
        const eid_t target = A->nnz * b / B;
        vid_t lo = rb[b - 1], hi = nr;
        //duadikh anazhthsh gia na brethoun prwth grammh pou 
        //ta nnz ftanoun/ksepernoun tartget
        while (lo < hi) {
            const vid_t mid = lo + (hi - lo) / 2;
            if (A->row_ptr[mid] < target) lo = mid + 1;
            else hi = mid;
        }
        //apothhkeush oriou grammhs
        rb[b] = lo;
    }
    //parallhlh ektelesh gia kathe block
    #pragma omp parallel for schedule(static, 1)
    for (b = 0; b < B; ++b) {
        //c[j] posa nnz anhkoun sthn sthlh j                              
        vid_t *c = cnt + (size_t)b * nc, i; eid_t e;
        //mhdenismos
        memset(c, 0, (size_t)nc * sizeof(vid_t));
        for (i = rb[b]; i < rb[b + 1]; ++i)
            for (e = A->row_ptr[i]; e < A->row_ptr[i + 1]; ++e)
                c[A->col_idx[e]]++;
    }
    #pragma omp parallel for schedule(static)
    for (cb = 0; cb < nchunks; ++cb) {
        //oria chunk cb 
        const vid_t lo = cb * CCH, hi = (lo + CCH < nc) ? lo + CCH : nc;
        int bb; vid_t j;
        for (bb = 0; bb < B; ++bb) {
            vid_t *c = cnt + (size_t)bb * nc;
            for (j = lo; j < hi; ++j) {
                const vid_t v = c[j];
                c[j] = (vid_t)AT->row_ptr[j + 1];
                AT->row_ptr[j + 1] += v;
            }
        }
    }
    scan_incl_eid(AT->row_ptr + 1, nc);
    #pragma omp parallel for schedule(static, 1)
    for (b = 0; b < B; ++b) {
        vid_t *c = cnt + (size_t)b * nc, i; eid_t e;
        for (i = rb[b]; i < rb[b + 1]; ++i)
            for (e = A->row_ptr[i]; e < A->row_ptr[i + 1]; ++e) {
                const vid_t j = A->col_idx[e];
                const eid_t pos = AT->row_ptr[j] + c[j]++;
                AT->col_idx[pos] = i;
                AT->val[pos] = A->val[e];
            }
    }
    xfree(cnt);
    free(rb);
}

//bhma 1 t-SNE se morfh CSR
void step1_compute_P(const CSRMatrix *W, const Params *prm,
                     real_t *beta, CSRMatrix *P, PhaseTimers *T) {

    const vid_t n = W->n_rows;
    const real_t twon = 2.0 * (real_t)n;
    CSRMatrix Pc, PT;
    vid_t i;
    int unconv = 0;
    eid_t nnz;

    //ksekinhma xronometrou gia fash dixotomhshs
    TIMER_START(bis);
    csr_alloc(&Pc, n, n, W->nnz);
    //parallhlh antigrafh grammwn sthlwn
    par_copy(Pc.row_ptr, W->row_ptr, ((size_t)n + 1) * sizeof(eid_t));
    par_copy(Pc.col_idx, W->col_idx, (size_t)W->nnz * sizeof(vid_t));
    set_sched(g_chunk_rows);
    //idiwtiko antigrafo unconv pou meta prosthetei sunolo sto telos
    #pragma omp parallel for schedule(runtime) reduction(+:unconv)
    for (i = 0; i < n; ++i) {
        const eid_t s = W->row_ptr[i];
        if (!perplexity_row_ref(W->val + s, (vid_t)(W->row_ptr[i + 1] - s), prm, Pc.val + s, &beta[i])) ++unconv;
    }
    T->bisect_unconverged = unconv;
    TIMER_STOP(T, PH_P_BISECT, bis);

    TIMER_START(sym);
    omp_transpose(&Pc, &PT);
    csr_alloc(P, n, n, 0);
    set_sched(g_chunk_rows);
    #pragma omp parallel for schedule(runtime)
    //gia kathe grammh i metra nnz
    for (i = 0; i < n; ++i) P->row_ptr[i + 1] = symm_row_count(&Pc, &PT, i);
    scan_incl_eid(P->row_ptr + 1, n);
    nnz = P->row_ptr[n];
    //prosarmozei tous pinakes sto akrives megethos nnz
    csr_resize_nnz(P, nnz);
    set_sched(g_chunk_rows);
    #pragma omp parallel for schedule(runtime)
    //gemisma grammhs i tou P me summetrikes kanonikopoihmenes times
    for (i = 0; i < n; ++i) symm_row_fill(&Pc, &PT, i, twon, P->row_ptr[i], P->col_idx, P->val);
    TIMER_STOP(T, PH_P_SYMM, sym);

    csr_free(&Pc); csr_free(&PT);
}

//parallhlos upologismos elktikwn dynamewn
void step2_attraction(const CSRMatrix *P, const Embedding *Y, real_t *f_attr, PhaseTimers *T) {
    const vid_t n = P->n_rows;
    vid_t i;
    TIMER_START(att);
    set_sched(g_chunk_rows);
    #pragma omp parallel for schedule(runtime)
    for (i = 0; i < n; ++i)
        attr_row(P, Y->xy, i, &f_attr[2 * (size_t)i], &f_attr[2 * (size_t)i + 1]);
    TIMER_STOP(T, PH_ATTR, att);
}

//xwrismos se 4 tetarthmoria enos megalou kombou tou quadtree
static void partition_big_node(AdaptiveQuadtree *T, const real_t *xy, int32_t id, int32_t cnt[4], int nt_max) {
    const QTNode *nd = &T->node[id];
    const QTGeom *g = &T->geom[id];
    const vid_t b = nd->qt_start, c = nd-> point_count;
    vid_t *old_points = T->old_points, *scr = T->scratch;
    //desmeuontai 64 bytes ena cache line gia apofugh flase sharing ana nhma
    /*
    https://en.wikipedia.org/wiki/False_sharing
    If two processors operate on independent data in the same memory address
    region storable in a single line, the cache coherency mechanisms
    in the system may force the whole line across the bus or interconnect
    with every data write, forcing memory stalls in addition
    to wasting system bandwidth.
    */
    int32_t *hist = (int32_t *)xmalloc((size_t)nt_max * 16 * sizeof(int32_t));

    #pragma omp parallel num_threads(nt_max)
    {
        //arithmos trexwntos nhmatos kai thread max num
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        const vid_t lo = b + (vid_t)((int64_t)c * t / nt), hi = b + (vid_t)((int64_t)c * (t + 1) / nt);
        //deikths mono sta stoixeia nhmatos
        int32_t *h = hist + (size_t)t * 16;
        vid_t s;
        h[0] = h[1] = h[2] = h[3] = 0;
        //brhskoume se pio sapo ta 4 tetarthmoria anhkei to shmeio kai anebazei ton metrhth tou nhmatos
        for (s = lo; s < hi; ++s) {
            const size_t p = (size_t)old_points[s];
            ++h[qt_quadrant(xy[2 * p], xy[2 * p + 1], g->cx, g->cy)];
        }
        //kanena nhma den proxoraei an den teleiwsoun ta upoloipa
        #pragma omp barrier
        //seiriakh ektelesh pou tha katsei o kathenas
        #pragma omp single
        {
            int32_t run = 0; int q, u;
            for (q = 0; q < 4; ++q) {
                cnt[q] = 0;
                for (u = 0; u < nt; ++u) {
                    int32_t *hu = hist + (size_t)u * 16;
                    //apo poia sxetikh thesh na grapsei ta shmeia
                    hu[4 + q] = run;
                    run += hu[q];
                    cnt[q] += hu[q];
                }
            }
        }
        //grafoume ston scr kai epistrefoume ston old_points         
        for (s = lo; s < hi; ++s) {
            const size_t p = (size_t)old_points[s];
            const int q = qt_quadrant(xy[2 * p], xy[2 * p + 1], g->cx, g->cy);
            scr[b + h[4 + q]++] = old_points[s];
        }
        #pragma omp barrier
        //kathe nhma antigrafei to diko t kommati spo scr sto old_points
        memcpy(old_points + lo, scr + lo, (size_t)(hi - lo) * sizeof(vid_t));
    }
    xfree(hist);
}

//dhmiourgeia quadtree epipedo pros epipedo
void step3a_build_tree(const Embedding *Y, const Params *prm, AdaptiveQuadtree *Tr, PhaseTimers *T) {
    const vid_t n = Y->n;
    const int nt = g_nthreads;
    //katofli megalou kombou
    const int32_t big = g_big;
    const size_t bigcap = (size_t)n / (size_t)big + 8;
    int32_t *cnt, *biglist, *biglist2, nbig = 0;
    eid_t *cs;
    real_t minx = Y->xy[0], maxx = Y->xy[0], miny = Y->xy[1], maxy = Y->xy[1];
    vid_t i, s;
    int L;
    //gia na mhn exoume compiler warning
    (void)prm;

    TIMER_START(bld);
    //parallhlh anazhthsh mikrotero/megalytero x kai y
    //me reduction() kathe nima tha vrei ta dika tou min/max kai sto telos ta synenonei me asfaleia
    #pragma omp parallel for schedule(static) reduction(min:minx,miny) reduction(max:maxx,maxy)
    for (i = 1; i < n; ++i) {
        const real_t x = Y->xy[2 * (size_t)i], y = Y->xy[2 * (size_t)i + 1];
        if (x < minx) minx = x;
        if (x > maxx) maxx = x;
        if (y < miny) miny = y;
        if (y > maxy) maxy = y;
    }
    //ftiakse to dentro me ta oria p brhkame
    qt_root_init(Tr, minx, maxx, miny, maxy);
    //gemise parallhla to dentro, sthn arxh fusikh seira
    #pragma omp parallel for schedule(static)
    for (i = 0; i < n; ++i) Tr->old_points[i] = i;

    cnt = (int32_t *)xmalloc(4 * (size_t)n * sizeof(int32_t));
    cs = (eid_t *)xmalloc(((size_t)n + 1) * sizeof(eid_t));
    biglist = (int32_t *)xmalloc(bigcap * sizeof(int32_t));
    biglist2 = (int32_t *)xmalloc(bigcap * sizeof(int32_t));
    //an i rizaden einai fyllo kai > big simeia thn vazei sthn biglist
    if (!Tr->node[0].is_leaf && Tr->node[0]. point_count > big) biglist[nbig++] = 0;

    //loupa epipedo pros epipedo
    for (L = 0; L < Tr->max_depth; ++L) {
        const int32_t f0 = Tr->level_start[L], nf = Tr->level_start[L + 1] - f0;
        //1 otan panw apo 1 nhma, megai komboi kai ligoteroi apo nhmata
        const int use_intra = (nt > 1 && nbig > 0 && nbig < nt);
        int32_t f, k, nb2 = 0;
        eid_t total;

        //an megalos kombos xrhsimopoihse ola ta nhmata gia diaxwrismo
        if (use_intra)
            for (k = 0; k < nbig; ++k)
                partition_big_node(Tr, Y->xy, biglist[k], cnt + 4 * (size_t)(biglist[k] - f0), nt);

        //kathe nhma painei 8 kombous dynamika giati kathe kombos den exei idia shmeia
        #pragma omp parallel for schedule(dynamic, 8)
        for (f = 0; f < nf; ++f) {
            const QTNode *nd = &Tr->node[f0 + f];
            //an fullo h megalo den to ksanaxwrizoume
            if (nd->is_leaf || (use_intra && nd-> point_count > big)) continue;
            //kathe nhma xwrizei ton kombo sta 4 kai graphei thn dikh t 4ada mesa ston cnt
            qt_partition_node(Tr, Y->xy, f0 + f, cnt + 4 * (size_t)f);
        }

        #pragma omp parallel for schedule(static)
        //posa mi kena paidia tha ftiaxtei
        for (f = 0; f < nf; ++f)
            cs[f] = Tr->node[f0 + f].is_leaf ? 0 : qt_nonempty(cnt + 4 * (size_t)f);
        //cs[f] leei posa paidia exoun ftiaxtei mexri kai ton komvo f
        scan_incl_eid(cs, nf);

        //sunoliko plhthos newn paidiwn pou tha dhmiourghthoun epomeno epipedo
        total = nf > 0 ? cs[nf - 1] : 0;
        if (total == 0) break;
        //desmeush mnhmhs gia neous kombous
        qt_reserve_nodes(Tr, Tr->n_nodes + (int32_t)total);
        {
            const int32_t base = Tr->n_nodes;
            #pragma omp parallel for schedule(static)
            for (f = 0; f < nf; ++f)
                if (!Tr->node[f0 + f].is_leaf) {
                    const int32_t ne = qt_nonempty(cnt + 4 * (size_t)f);
                    //kombo p den einai fllo gia na dimiourghsei ta paidia tou stis sostes theseis
                    qt_emit_children(Tr, f0 + f, cnt + 4 * (size_t)f, base + (int32_t)(cs[f] - ne), Tr->max_depth);
                }
        }
        for (k = 0; k < nbig; ++k) {
            const QTNode *nd = &Tr->node[biglist[k]];
            int q;
            for (q = 0; q < 4; ++q) {
                const int32_t c = nd->child[q];
                //den einai fyllo kai exei > big simeia to vazei biglist2
                if (c != QT_NONE && !Tr->node[c].is_leaf && Tr->node[c]. point_count > big) biglist2[nb2++] = c;
            }
        }
        //antallagi tous deiktes biglist kai biglist2, kai kanei nbig = nb2
        { int32_t *tmp = biglist; biglist = biglist2; biglist2 = tmp; nbig = nb2; }
        //enhmerwsh
        Tr->n_nodes += (int32_t)total;
        Tr->n_levels = L + 2;
        Tr->level_start[L + 2] = Tr->n_nodes;
    }

    #pragma omp parallel for schedule(static)
    for (s = 0; s < n; ++s) {
        const size_t p = (size_t)Tr->old_points[s];
        Tr->new_points[p] = s;
        //antigrafei tis syntetagmenes (x, y) tou p sti nea seira s
        Tr->ys[2 * (size_t)s] = Y->xy[2 * p];
        Tr->ys[2 * (size_t)s + 1] = Y->xy[2 * p + 1];
    }
    Tr->level_start[Tr->n_levels] = Tr->n_nodes;
    xfree(cnt); xfree(cs); xfree(biglist); xfree(biglist2);
    T->qt_levels = Tr->n_levels;
    TIMER_STOP(T, PH_QT_BUILD, bld);
}

//kentra mazas gia olous kombous paidiou
void step3b_centers_of_mass(AdaptiveQuadtree *Tr, PhaseTimers *T) {
    TIMER_START(com);
    #pragma omp parallel
    {
        int L;
        //apo to teleutaio mexri riza dentrou, kentro mazas goniou eksartatai apo paidia
        for (L = Tr->n_levels - 1; L >= 0; --L) {
            const int32_t lo = Tr->level_start[L], hi = Tr->level_start[L + 1];
            int32_t id;
            #pragma omp for schedule(static)
            //upolofismos kentrou barous dentrou
            for (id = lo; id < hi; ++id) qt_com_node(Tr, id);
        }
        //automato barrier, kanena nhma den parnaei epomeno epipedo
    }
    TIMER_STOP(T, PH_QT_COM, com);
}


void step3c_bh_walk(const AdaptiveQuadtree *Tr, const Params *prm,
                    real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T) {

    const real_t th2 = prm->th * prm->th;
    long long nv = 0, nl = 0;
    vid_t s;
    TIMER_START(walk);
    set_sched(g_chunk_pts);
    //kathe nhma dika t nv kai nl, telos ta athroizei
    #pragma omp parallel for schedule(runtime) reduction(+:nv,nl)
    for (s = 0; s < Tr->n; ++s) {
        const size_t i = (size_t)Tr->old_points[s];
        //brhskoume apostikh dunamh kai sumbolh shmeiou sto Z
        bh_walk_slot(Tr, s, th2, &rep_raw[2 * i], &rep_raw[2 * i + 1], &z_part[i], &nv, &nl);
    }
    //paralhlo athroisma
    *Z = z_reduce_omp(z_part, Tr->n);
    T->bh_nodes_visited = nv; T->bh_leaf_pairs = nl;
    TIMER_STOP(T, PH_BH_WALK, walk);
}

//enwnsei olous prohgoumenous upologismosus gia tlk apwstikh F kai klish
void step4_gradient(const real_t *f_attr, const real_t *rep_raw, real_t Z, vid_t n,
                    real_t *f_rep, real_t *grad, PhaseTimers *T) {

    const eid_t N = 2 * (eid_t)n, CH = 8192, nch = (N + CH - 1) / CH;
    eid_t c;
    TIMER_START(grd);
    #pragma omp parallel for schedule(static)
    for (c = 0; c < nch; ++c) {
        //upologismos oriwn gia kathe nhma
        const eid_t lo = c * CH, hi = (lo + CH < N) ? lo + CH : N;
        grad_range(f_attr, rep_raw, Z, lo, hi, f_rep, grad);
    }
    TIMER_STOP(T, PH_GRAD, grd);
}

//methodos O(n^2)
void direct_repulsion(const Embedding *Y, real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T)
{
    const vid_t n = Y->n;
    vid_t i;
    TIMER_START(dir);
    #pragma omp parallel for schedule(static)
    for (i = 0; i < n; ++i)
        direct_point(Y->xy, n, i, &rep_raw[2 * (size_t)i], &rep_raw[2 * (size_t)i + 1], &z_part[i]);
    *Z = z_reduce_omp(z_part, n);
    TIMER_STOP(T, PH_DIRECT_REP, dir);
}