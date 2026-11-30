#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ext.h"
#include "kernels_ext.h"
#include "mem.h"

#define SCHED_STATIC  0
#define SCHED_DYNAMIC 1
#define SCHED_GUIDED  2

#if defined(__x86_64__) || defined(__i386__)
#define CPU_RELAX() __builtin_ia32_pause()
#else
#define CPU_RELAX() ((void)0)
#endif

static int g_sched = SCHED_DYNAMIC, g_chunk_rows = 64, g_chunk_pts = 64;
static int32_t g_big = 16384;
static int g_spin = 0;

////////////////////////////////////////////////////////////////////////////
//                  KOMMATI YLOPOIHSHS SPIN-THEN-BLOCK
//FASH 1: nhma elegxei epaneilhmena an alakse kati 
//FASH 2: an perasei xrono xwris allagh ,nhma pernei mutex kai dinei CPU se alla nhmata
typedef struct { 
    pthread_mutex_t mu; //mutex
    pthread_cond_t cv; //conditional variable p koimountai ta nhmata
    //volatile gia ton compiler mhn thaiwrei automata oti h timh den allazei apo allo nhma
    volatile unsigned gen; //genia
} Gate;

//dhmiourgeia katastrofh
static void gate_init(Gate *g) { 
    pthread_mutex_init(&g->mu, NULL); 
    pthread_cond_init(&g->cv, NULL); 
    g->gen = 0; 
}
static void gate_destroy(Gate *g) { 
    pthread_mutex_destroy(&g->mu); 
    pthread_cond_destroy(&g->cv); 
}

//epistrefei trexousa timh gen
static unsigned gate_peek(Gate *g) {
#ifdef TSNE_ATOMICS
    //an flag energopoihmeno xrhsimopoiei atomix leitourgies
    return __atomic_load_n(&g->gen, __ATOMIC_ACQUIRE);
#else
    unsigned v;
    pthread_mutex_lock(&g->mu); 
    v = g->gen; 
    pthread_mutex_unlock(&g->mu);
    return v;
#endif
}

//proxoraei gate kai ksupna ta nhmata p perimenoun
static void gate_open(Gate *g) {
    //kleidwse mu
    pthread_mutex_lock(&g->mu);
#ifdef TSNE_ATOMICS
    __atomic_store_n(&g->gen, g->gen + 1u, __ATOMIC_RELEASE);
#else
    g->gen++;
#endif
    //ksupna nhmata p perimenoun
    pthread_cond_broadcast(&g->cv);
    //kseklidwse to mu
    pthread_mutex_unlock(&g->mu);
}

//perimenei mexri gen na ginei != seen 
static void gate_wait(Gate *g, unsigned seen) {
    int i;
    //kanei ews g_spin epanalupseis elegxontas an allakse h genia
    for (i = 0; i < g_spin; ++i) { 
        if (gate_peek(g) != seen) return; //return amesws gia apofugh mu
        CPU_RELAX(); //mikrh paush ston broxo
    }
    //kleidwma gia asfalh metabash se anamwnh
    pthread_mutex_lock(&g->mu);
    //anamonh
    while (g->gen == seen) pthread_cond_wait(&g->cv, &g->mu);
    //ksekleidoma kai eksodos
    pthread_mutex_unlock(&g->mu);
}
//////////////////////////////////////////////////////////////////////////////////////////////
//          BARRIER
//osa nhmata ftasoun nwris na kanoun spin-then-block mexri na ftasei teleutaio nhma

typedef struct { 
    pthread_mutex_t mu; 
    int nt, arrived; 
    Gate g; //eswterikh pulh p eidopoiei ta nhmata p perimenoun molis sumblhrwthei arithmos
} Barrier;

static void barrier_init(Barrier *b, int nt) { pthread_mutex_init(&b->mu, NULL); 
    b->nt = nt; 
    b->arrived = 0; 
    gate_init(&b->g); 
}
static void barrier_destroy(Barrier *b) { 
    pthread_mutex_destroy(&b->mu); 
    gate_destroy(&b->g); 
}
//spin-then-block mexri na ftasoun kai ta nt nhmata
static void barrier_wait(Barrier *b) {
    unsigned seen;
    pthread_mutex_lock(&b->mu);
    //an eftase to teleutaio nhma
    if (++b->arrived == b->nt) { 
        b->arrived = 0; 
        //ksekleidoma
        pthread_mutex_unlock(&b->mu); 
        gate_open(&b->g); 
        return; 
    }
    //an ena nhma ftasei nwritera
    seen = gate_peek(&b->g);
    pthread_mutex_unlock(&b->mu);
    gate_wait(&b->g, seen);
}
///////////////////////////////////////////////////////////////////////////////
//                          Chunk dispenser 
//dunamiko moirasma diasthmatos ergasias
typedef struct { 
    pthread_mutex_t mu; 
    eid_t next; //epomenos deikths stoixeiou pou den exei anatethei
} Disp;

//epomeno diatheshmo kommati gia ena sunolo n stoixeiwn
static int disp_take(Disp *d, eid_t n, int kind, eid_t chunk, int nt, eid_t *lo, eid_t *hi) {
#ifdef TSNE_ATOMICS
    if (kind == SCHED_DYNAMIC) {
        const eid_t s = __atomic_fetch_add(&d->next, chunk, __ATOMIC_RELAXED);
        if (s >= n) return 0;
        *lo = s; *hi = (s + chunk < n) ? s + chunk : n;
        return 1;
    } else {
        eid_t s = __atomic_load_n(&d->next, __ATOMIC_RELAXED);
        for (;;) {
            eid_t sz;
            if (s >= n) return 0;
            sz = (n - s) / (2 * nt); if (sz < chunk) sz = chunk; if (s + sz > n) sz = n - s;
            if (__atomic_compare_exchange_n(&d->next, &s, s + sz, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { *lo = s; *hi = s + sz; return 1; }
        }
    }
#else
    eid_t s, sz;
    //kleidoma gia na mporei mono ena nhma na na diavasei aki allaksei koinoxrhsto metrhth
    pthread_mutex_lock(&d->mu);
    s = d->next;\
    //an 1 exoun ola ta stoixeia hdh moirastei
    if (s >= n) { 
        pthread_mutex_unlock(&d->mu); 
        return 0; 
    }
    sz = chunk;
    //an dynamic meiomeno kommati analoga posa stoixeia menoun
    if (kind == SCHED_GUIDED) { 
        sz = (n - s) / (2 * nt); 
        if (sz < chunk) sz = chunk; 
    }
    //an ksepernaei n kobei to sz se n - s gia na mhn bgei ektws oriwn
    if (s + sz > n) sz = n - s;
    d->next = s + sz;
    pthread_mutex_unlock(&d->mu);
    //diasthma ergasias
    *lo = s; *hi = s + sz;
    return 1;
#endif
}
///////////////////////////////////////////////////////////////////////////////////
//                  THREAD POOL
//krataei zwntana nt-1 ergatika nhmata se olhn thn diarkeia ekteleshs 
//etsi apofeugete sunexhs dhmiourgeia kai katastrofh nhmatwn

static struct {
    int nt; //arithmos nhmatwn
    pthread_t *th;//handles nhmatwn
    Gate job;//pulh ekinnhshs neas ergasias
    Barrier bar;//fragmos telous ergasias
    void (*fn)(int, void *); //deikths sunarthsh ergasias
    void *arg;//to idio
    int quit;//shmaia termatismou
    Disp disp;//dispenser gia dunamiko/guided moirasma
} P;

//ketnrikh loupa nhmatos, perimenei shma gia douleiua, thn ektelei , suxronizete kai gurizei anamonh
static void *worker_main(void *a) {
    const int tid = (int)(intptr_t)a;
    unsigned seen = 0;
    for (;;) {
        gate_wait(&P.job, seen);
        seen = gate_peek(&P.job);
        if (P.quit) break;
        P.fn(tid, P.arg);
        barrier_wait(&P.bar);
    }
    return NULL;
}

//arxhkopoiei to pool me nt nhmata
static void pool_start(int nt) {
    const char *e = getenv("TSNE_SPIN");
    int t;
#ifdef TSNE_ATOMICS
    g_spin = e ? atoi(e) : 2000;
#else
    g_spin = e ? atoi(e) : 20;
#endif
    P.nt = nt; P.quit = 0; P.fn = NULL; P.arg = NULL;
    gate_init(&P.job); 
    //arxikopoiei to barrier gia nt nhmata wste na perhmenoun ola sto telos kathe ergasias
    barrier_init(&P.bar, nt);
    pthread_mutex_init(&P.disp.mu, NULL); 
    P.disp.next = 0; //deikths moirasmatos douleias
    P.th = (pthread_t *)calloc((size_t)nt, sizeof(pthread_t));
    for (t = 1; t < nt; ++t)
    //dhmiourghse to t osto nhma, ksekina apo worker_main kai perna t ws arithmos tautothtas
        if (pthread_create(&P.th[t], NULL, worker_main, (void *)(intptr_t)t) != 0) { fprintf(stderr, "pthread_create failed\n"); abort(); }
}
static void pool_stop(void) {
    int t;
    if (P.nt == 0) return;
    if (P.nt > 1) {
        P.quit = 1;
        gate_open(&P.job);
        for (t = 1; t < P.nt; ++t) pthread_join(P.th[t], NULL);
    }
    gate_destroy(&P.job); barrier_destroy(&P.bar); pthread_mutex_destroy(&P.disp.mu);
    free(P.th); P.th = NULL; P.nt = 0;
}

//bebaiwsh oti pool adeio
static void ensure_pool(void) { if (P.nt == 0) pool_start(1); }

//pare sunarthsh ergasias kai trekse thn se ola ta nhmata tou pool
static void pool_run(void (*fn)(int, void *), void *arg) {
    ensure_pool();
    //an uparxei mono ena nhma trekse apeutheias
    if (P.nt == 1) { fn(0, arg); return; }
    P.fn = fn; P.arg = arg;
    gate_open(&P.job);
    fn(0, arg);
    barrier_wait(&P.bar);
}

////////////////////////////////////////////////////////////////////////////////////

const char *backend_name(void) { return "pthreads"; }
void backend_init(int nthreads) { pool_stop(); pool_start(nthreads < 1 ? 1 : nthreads); }
void backend_shutdown(void) { pool_stop(); }
void backend_configure(const Params *prm) {
    g_sched = prm->sched_kind; g_chunk_rows = prm->chunk_rows; g_chunk_pts = prm->chunk_pts;
    g_big = prm->qt_big_node > 0 ? prm->qt_big_node : 16384;
}

/////////////////////////////////////////////////////////////////////////////////////
//#pragma omp parallel for me Pthreads

//tupos sunarthshs pou epeksergazetai kommati low,hogh broxou
typedef void (*range_fn)(void *ctx, int tid, eid_t lo, eid_t hi);

//apafasise poia kommatia tha parei to tid
static void sched_loop(int tid, eid_t n, int kind, eid_t chunk, range_fn f, void *ctx) {
    const int nt = P.nt;
    eid_t lo, hi;
    if (n <= 0) return;
    //an static kopse isa kommatia
    if (kind == SCHED_STATIC) {
        lo = n * tid / nt; hi = n * (tid + 1) / nt;
        if (hi > lo) f(ctx, tid, lo, hi);
        return;
    }
    if (chunk < 1) chunk = 1;
    //an dynamic zhta diadoxika kommatia ergasias
    while (disp_take(&P.disp, n, kind, chunk, nt, &lo, &hi)) f(ctx, tid, lo, hi);
}

//ola ta orismata broxou
typedef struct { 
    eid_t n; 
    int kind; 
    eid_t chunk; 
    range_fn f; 
    void *ctx; 
} PFArgs;

//anoigei paketo PFArgs kai kalei sched_loop
static void pf_job(int tid, void *a) { PFArgs *p = (PFArgs *)a; sched_loop(tid, p->n, p->kind, p->chunk, p->f, p->ctx); }
//ektelese parallhlo broxo
static void parallel_for(eid_t n, int kind, eid_t chunk, range_fn f, void *ctx) {
    PFArgs a;
    ensure_pool();
    P.disp.next = 0;
    a.n = n; a.kind = kind; a.chunk = chunk; a.f = f; a.ctx = ctx;
    pool_run(pf_job, &a);
}

/* ======================= Helpers ======================= */

typedef struct { 
    void *dst; 
    const void *src; 
    size_t bytes; 
} CopyCtx; //oti xreiazetai kathe nhma gia antigrafh

#define COPY_CH ((size_t)1 << 20)

static void copy_range(void *c, int tid, eid_t lo, eid_t hi) {

    CopyCtx *x = (CopyCtx *)c; eid_t k; (void)tid;
    for (k = lo; k < hi; ++k) {
        const size_t o = (size_t)k * COPY_CH, len = (x->bytes - o < COPY_CH) ? x->bytes - o : COPY_CH;
        memcpy((char *)x->dst + o, (const char *)x->src + o, len);
    }
}

//parallhlh antigrafh bytes apo to src sto dst
static void par_copy(void *dst, const void *src, size_t bytes) {

    CopyCtx c; c.dst = dst; c.src = src; c.bytes = bytes;
    parallel_for((eid_t)((bytes + COPY_CH - 1) / COPY_CH), SCHED_STATIC, 1, copy_range, &c);
}

//upologizei inclusive prefix sum
static void scan_spmd(int tid, eid_t *a, eid_t n, eid_t *off){

    const int nt = P.nt;
    const eid_t lo = n * tid / nt, hi = n * (tid + 1) / nt;
    eid_t k, base = 0;
    int u;
    for (k = lo + 1; k < hi; ++k) a[k] += a[k - 1];
    off[tid + 1] = (hi > lo) ? a[hi - 1] : 0;
    barrier_wait(&P.bar);
    for (u = 1; u <= tid; ++u) base += off[u];
    for (k = lo; k < hi; ++k) a[k] += base;
}

typedef struct { eid_t *a; eid_t n; eid_t *off; } ScanArgs;
static void scan_job(int tid, void *p) { ScanArgs *s = (ScanArgs *)p; scan_spmd(tid, s->a, s->n, s->off); }
static void scan_incl_eid(eid_t *a, eid_t n) {

    ensure_pool();
    //seiriakh ektelesh gia mikro pinaka
    if (n < 16384 || P.nt == 1) { eid_t i; for (i = 1; i < n; ++i) a[i] += a[i - 1]; }
    else {
        ScanArgs s; s.a = a; s.n = n; s.off = (eid_t *)calloc((size_t)P.nt + 1, sizeof(eid_t));
        pool_run(scan_job, &s);
        free(s.off);
    }
}

//parallhlh athroish times Z ana block kai meta prosthesh se statherh seira
typedef struct { const real_t *a; vid_t n; real_t *part; } ZCtx;
static void z_range(void *c, int tid, eid_t lo, eid_t hi) {

    ZCtx *z = (ZCtx *)c; eid_t b; (void)tid;
    for (b = lo; b < hi; ++b) z->part[b] = z_block_sum(z->a, z->n, (vid_t)b);
}
static real_t z_reduce_pt(const real_t *a, vid_t n) {

    const vid_t nb = z_nblocks(n);
    ZCtx z; real_t tot = 0.0; vid_t b;
    z.a = a; z.n = n; z.part = (real_t *)malloc(((size_t)nb + 1) * sizeof(real_t));
    parallel_for(nb, SCHED_STATIC, 1, z_range, &z);
    for (b = 0; b < nb; ++b) tot += z.part[b];
    free(z.part);
    return tot;
}

/* ======================= Parallel transpose (same algorithm as the OpenMP backend) ======================= */
typedef struct { 
    const CSRMatrix *A; 
    CSRMatrix *AT; 
    vid_t *cnt; 
    vid_t *rb; 
    vid_t nc; 
} TrCtx; //Transpose and normal CSR
#define TR_CCH 4096
//posa stoixeia anhkoun se kathe sthlh ana mplok grammwn
static void tr_count(void *c, int tid, eid_t lo, eid_t hi) {
    TrCtx *x = (TrCtx *)c; eid_t b; (void)tid;
    for (b = lo; b < hi; ++b) {
        vid_t *cc = x->cnt + (size_t)b * x->nc, i; eid_t e;
        memset(cc, 0, (size_t)x->nc * sizeof(vid_t));
        for (i = x->rb[b]; i < x->rb[b + 1]; ++i)
            for (e = x->A->row_ptr[i]; e < x->A->row_ptr[i + 1]; ++e) cc[x->A->col_idx[e]]++;
    }
}
//theseis/megethoi ana sthlh
static void tr_colscan(void *c, int tid, eid_t lo, eid_t hi) {
    TrCtx *x = (TrCtx *)c; eid_t cb; (void)tid;
    for (cb = lo; cb < hi; ++cb) {
        const vid_t a = (vid_t)(cb * TR_CCH), b = (a + TR_CCH < x->nc) ? a + TR_CCH : x->nc;
        int bb; vid_t j;
        for (bb = 0; bb < P.nt; ++bb) {
            vid_t *cc = x->cnt + (size_t)bb * x->nc;
            for (j = a; j < b; ++j) { const vid_t v = cc[j]; cc[j] = (vid_t)x->AT->row_ptr[j + 1]; x->AT->row_ptr[j + 1] += v; }
        }
    }
}
//gemisma anastrofou pinaka
static void tr_fill(void *c, int tid, eid_t lo, eid_t hi) {
    TrCtx *x = (TrCtx *)c; eid_t b; (void)tid;
    for (b = lo; b < hi; ++b) {
        vid_t *cc = x->cnt + (size_t)b * x->nc, i; eid_t e;
        for (i = x->rb[b]; i < x->rb[b + 1]; ++i)
            for (e = x->A->row_ptr[i]; e < x->A->row_ptr[i + 1]; ++e) {
                const vid_t j = x->A->col_idx[e];
                const eid_t pos = x->AT->row_ptr[j] + cc[j]++;
                x->AT->col_idx[pos] = i; x->AT->val[pos] = x->A->val[e];
            }
    }
}
//paragei pinaka A^T
static void pt_transpose(const CSRMatrix *A, CSRMatrix *AT) {
    //grammes k sthles t A
    const vid_t nr = A->n_rows, nc = A->n_cols;
    //arithmos block isos me ton arithmo nhmatwn
    const int B = P.nt;
    TrCtx x; int b;
    x.A = A; x.AT = AT; x.nc = nc;
    x.cnt = (vid_t *)xmalloc((size_t)B * (size_t)nc * sizeof(vid_t));
    x.rb = (vid_t *)malloc(((size_t)B + 1) * sizeof(vid_t));
    csr_alloc(AT, nc, nr, A->nnz);
    x.rb[0] = 0; x.rb[B] = nr;
    //upologismos endiamesou oriou grammwn gia na exei kathe block iso ogko mh mhdenikwn stoixeiwn
    for (b = 1; b < B; ++b) {
        const eid_t target = A->nnz * b / B;
        //duadikh anazhthsh
        vid_t lo = x.rb[b - 1], hi = nr;
        while (lo < hi) { const vid_t mid = lo + (hi - lo) / 2; if (A->row_ptr[mid] < target) lo = mid + 1; else hi = mid; }
        x.rb[b] = lo;
    }
    //posa stoixeia tou block peftoun se kathe sthlh
    parallel_for(B, SCHED_STATIC, 1, tr_count, &x); 
    //upologismos offsets ana block kai ta plhthh ana sthlh
    parallel_for((eid_t)(((eid_t)nc + TR_CCH - 1) / TR_CCH), SCHED_STATIC, 1, tr_colscan, &x);
    scan_incl_eid(AT->row_ptr + 1, nc);
    parallel_for(B, SCHED_STATIC, 1, tr_fill, &x);
    xfree(x.cnt); free(x.rb);
}

///////////////////////////////////STEP 1
typedef struct { const CSRMatrix *W; const Params *prm; CSRMatrix *Pc; real_t *beta; int *unc; } S1a;
//pithanothtes gia tis grammes lo ews hi-1
static void s1a_range(void *c, int tid, eid_t lo, eid_t hi) {
    S1a *x = (S1a *)c; eid_t i; int u = 0;
    for (i = lo; i < hi; ++i) {
        const eid_t s = x->W->row_ptr[i];
        if (!perplexity_row_ref(x->W->val + s, (vid_t)(x->W->row_ptr[i + 1] - s), x->prm, x->Pc->val + s, &x->beta[i])) ++u;
    }
    x->unc[tid * 16] += u;
}
typedef struct { const CSRMatrix *A, *B; CSRMatrix *P; real_t twon; } S1b;
//mettrhma stoixeiwn
static void s1b_count(void *c, int tid, eid_t lo, eid_t hi) {
    S1b *x = (S1b *)c; eid_t i; (void)tid;
    for (i = lo; i < hi; ++i) x->P->row_ptr[i + 1] = symm_row_count(x->A, x->B, (vid_t)i);
}
//gemisma sthlwn pinaka
static void s1b_fill(void *c, int tid, eid_t lo, eid_t hi) {
    S1b *x = (S1b *)c; eid_t i; (void)tid;
    for (i = lo; i < hi; ++i) symm_row_fill(x->A, x->B, (vid_t)i, x->twon, x->P->row_ptr[i], x->P->col_idx, x->P->val);
}

//telikos summetrikos pinakas pithanothtwn
void step1_compute_P(const CSRMatrix *W, const Params *prm, real_t *beta, CSRMatrix *P_out, PhaseTimers *T) {
    const vid_t n = W->n_rows;
    CSRMatrix Pc, PT;
    S1a a; S1b b;
    //ana nhma pose grammes den suglinan
    int *unc, t, unconv = 0;
    //thread pool energo
    ensure_pool();

    TIMER_START(bis);
    csr_alloc(&Pc, n, n, W->nnz);
    //parallhlh antigrafh row_ptr tou W sto pc
    par_copy(Pc.row_ptr, W->row_ptr, ((size_t)n + 1) * sizeof(eid_t));
    //parallhlh antigrafh col_idx tou W sto pc
    par_copy(Pc.col_idx, W->col_idx, (size_t)W->nnz * sizeof(vid_t));
    //64 bytes gia na mhn sugkrouwntai cache lines
    unc = (int *)calloc((size_t)P.nt * 16, sizeof(int));
    a.W = W; a.prm = prm; a.Pc = &Pc; a.beta = beta; a.unc = unc;
    parallel_for(n, g_sched, g_chunk_rows, s1a_range, &a);
    //athroizei tis mh suglinouses grammes
    for (t = 0; t < P.nt; ++t) unconv += unc[t * 16];
    free(unc);
    T->bisect_unconverged = unconv;
    TIMER_STOP(T, PH_P_BISECT, bis);

    TIMER_START(sym);
    pt_transpose(&Pc, &PT);
    csr_alloc(P_out, n, n, 0);
    b.A = &Pc; b.B = &PT; b.P = P_out; b.twon = 2.0 * (real_t)n;
    parallel_for(n, g_sched, g_chunk_rows, s1b_count, &b);
    scan_incl_eid(P_out->row_ptr + 1, n);
    csr_resize_nnz(P_out, P_out->row_ptr[n]);
    parallel_for(n, g_sched, g_chunk_rows, s1b_fill, &b);
    TIMER_STOP(T, PH_P_SYMM, sym);

    csr_free(&Pc); csr_free(&PT);
}

/////////////////////////////////STEP 2
typedef struct { 
    const CSRMatrix *P; 
    const Embedding *Y; 
    real_t *f; 
} S2;
//attr_row gia ena nhma
static void s2_range(void *c, int tid, eid_t lo, eid_t hi) {
    S2 *x = (S2 *)c; eid_t i; (void)tid;
    for (i = lo; i < hi; ++i) attr_row(x->P, x->Y->xy, (vid_t)i, &x->f[2 * (size_t)i], &x->f[2 * (size_t)i + 1]);
}
//attraction step
void step2_attraction(const CSRMatrix *Pm, const Embedding *Y, real_t *f_attr, PhaseTimers *T) {
    S2 s; s.P = Pm; s.Y = Y; s.f = f_attr;
    TIMER_START(att);
    parallel_for(Pm->n_rows, g_sched, g_chunk_rows, s2_range, &s);
    TIMER_STOP(T, PH_ATTR, att);
}

///////////////////////////////PARALLHLO DENTRO
typedef struct {
    const Embedding *Y; AdaptiveQuadtree *Tr; int32_t big;
    int32_t *cnt; eid_t *cs; int32_t *biglist, *biglist2; int32_t nbig;
    int32_t *hist; eid_t *soff; real_t *mm;
    int L; int32_t f0, nf; int use_intra, stop; eid_t total; int32_t base;
} B3a;
//
static void b3a_level_setup(B3a *B) {
    AdaptiveQuadtree *Tr = B->Tr;
    if (B->L >= Tr->max_depth) { B->stop = 1; return; }
    //pou arxhzei
    B->f0 = Tr->level_start[B->L];
    //posous kombosu exei
    B->nf = Tr->level_start[B->L + 1] - B->f0;
    //flag gia na xrhsimopoihsoume nhmata
    B->use_intra = (P.nt > 1 && B->nbig > 0 && B->nbig < P.nt);
    P.disp.next = 0;
}
//spase se 4 tetarthmoria
static void b3a_passA(void *c, int tid, eid_t lo, eid_t hi) {
    B3a *B = (B3a *)c; eid_t f; (void)tid;
    for (f = lo; f < hi; ++f) {
        const QTNode *nd = &B->Tr->node[B->f0 + (int32_t)f];
        //an hdh fullo h einai megalos tha to spasoun nhmata meta
        if (nd->is_leaf || (B->use_intra && nd->point_count > B->big)) continue;
        qt_partition_node(B->Tr, B->Y->xy, B->f0 + (int32_t)f, B->cnt + 4 * (size_t)f);
    }
}
//posa nea mh kaina paidia tha dhmiourghsei o kombos
static void b3a_cs(void *c, int tid, eid_t lo, eid_t hi) {
    B3a *B = (B3a *)c; eid_t f; (void)tid;
    for (f = lo; f < hi; ++f) B->cs[f] = B->Tr->node[B->f0 + (int32_t)f].is_leaf ? 0 : qt_nonempty(B->cnt + 4 * (size_t)f);
}
//dhmiourghse tous neous kombous paidia
static void b3a_passB(void *c, int tid, eid_t lo, eid_t hi) {
    B3a *B = (B3a *)c; eid_t f; (void)tid;
    for (f = lo; f < hi; ++f)
        if (!B->Tr->node[B->f0 + (int32_t)f].is_leaf) {
            const int32_t ne = qt_nonempty(B->cnt + 4 * (size_t)f);
            qt_emit_children(B->Tr, B->f0 + (int32_t)f, B->cnt + 4 * (size_t)f, B->base + (int32_t)(B->cs[f] - ne), B->Tr->max_depth);
        }
}
//bazei nhmata na moirasoun shmeia se 4 tetarthmoria
static void b3a_coop(int tid, B3a *B, int32_t id) {
    AdaptiveQuadtree *T = B->Tr;
    const QTNode *nd = &T->node[id];
    const QTGeom *g = &T->geom[id];
    const real_t *xy = B->Y->xy;
    const int nt = P.nt;
    const vid_t b = nd->qt_start, c = nd->point_count;
    //diasthmata kathe nhmatos
    const vid_t lo = b + (vid_t)((int64_t)c * tid / nt), hi = b + (vid_t)((int64_t)c * (tid + 1) / nt);
    int32_t *h = B->hist + (size_t)tid * 16;
    int32_t *cnt = B->cnt + 4 * (size_t)(id - B->f0);
    vid_t s;
    h[0] = h[1] = h[2] = h[3] = 0;
    //metrhma tetarthmoriwn ana nhma
    for (s = lo; s < hi; ++s) {
        const size_t p = (size_t)T->old_points[s];
        ++h[qt_quadrant(xy[2 * p], xy[2 * p + 1], g->cx, g->cy)];
    }
    barrier_wait(&P.bar);
    //upologismos offsets apo nhma 0
    if (tid == 0) {
        int32_t run = 0; int q, u;
        for (q = 0; q < 4; ++q) {
            cnt[q] = 0;
            for (u = 0; u < nt; ++u) { int32_t *hu = B->hist + (size_t)u * 16; hu[4 + q] = run; run += hu[q]; cnt[q] += hu[q]; }
        }
    }
    barrier_wait(&P.bar);
    //kathe nhma diatrexei diasthma,brhskei tatarthmolrio kai to grafei T->scratch[b + h[4 + q]++]
    for (s = lo; s < hi; ++s) {
        const size_t p = (size_t)T->old_points[s];
        const int q = qt_quadrant(xy[2 * p], xy[2 * p + 1], g->cx, g->cy);
        T->scratch[b + h[4 + q]++] = T->old_points[s];
    }
    barrier_wait(&P.bar);
    memcpy(T->old_points + lo, T->scratch + lo, (size_t)(hi - lo) * sizeof(vid_t));
}
typedef struct { B3a *B; } FinCtx;
//basei ta shmeia sthn nea tous seira sto ys wste na tairiazoun me thn seira dentrou
static void b3a_fin(void *c, int tid, eid_t lo, eid_t hi) {
    B3a *B = (B3a *)c; AdaptiveQuadtree *Tr = B->Tr; const Embedding *Y = B->Y; eid_t s; (void)tid;
    for (s = lo; s < hi; ++s) {
        const size_t p = (size_t)Tr->old_points[s];
        Tr->new_points[p] = (vid_t)s;
        Tr->ys[2 * (size_t)s] = Y->xy[2 * p];
        Tr->ys[2 * (size_t)s + 1] = Y->xy[2 * p + 1];
    }
}

static void build_job(int tid, void *arg) {
    B3a *B = (B3a *)arg;
    AdaptiveQuadtree *Tr = B->Tr;
    const Embedding *Y = B->Y;
    const int nt = P.nt;
    const vid_t n = Y->n;

    {   
        //kathe nhma pernei kommati briskei min/max x,y kai gemizei old_points
        const vid_t lo = (vid_t)((int64_t)n * tid / nt), hi = (vid_t)((int64_t)n * (tid + 1) / nt);
        real_t *m = B->mm + (size_t)tid * 8;
        vid_t i;
        m[0] = m[1] = Y->xy[0]; m[2] = m[3] = Y->xy[1];
        for (i = lo; i < hi; ++i) {
            const real_t x = Y->xy[2 * (size_t)i], y = Y->xy[2 * (size_t)i + 1];
            if (x < m[0]) m[0] = x;
            if (x > m[1]) m[1] = x;
            if (y < m[2]) m[2] = y;
            if (y > m[3]) m[3] = y;
            Tr->old_points[i] = i;
        }
    }
    barrier_wait(&P.bar);
    //to nhma 0 enwnei min/max nhmatwn ftiaxnei 
    //riza kai etoimazei lista me megalous komnous
    if (tid == 0) {
        real_t minx = B->mm[0], maxx = B->mm[1], miny = B->mm[2], maxy = B->mm[3];
        int u;
        for (u = 1; u < nt; ++u) {
            const real_t *m = B->mm + (size_t)u * 8;
            if (m[0] < minx) minx = m[0];
            if (m[1] > maxx) maxx = m[1];
            if (m[2] < miny) miny = m[2];
            if (m[3] > maxy) maxy = m[3];
        }
        qt_root_init(Tr, minx, maxx, miny, maxy);
        B->nbig = 0;
        if (!Tr->node[0].is_leaf && Tr->node[0].point_count > B->big) B->biglist[B->nbig++] = 0;
        B->L = 0; B->stop = 0;
        b3a_level_setup(B);
    }
    barrier_wait(&P.bar);
    //kathe guros epomeno epipedo tou dentrou
    while (!B->stop) {
        int32_t k;
        //
        if (B->use_intra)
            for (k = 0; k < B->nbig; ++k) b3a_coop(tid, B, B->biglist[k]);
        //kathe nhma pairnei kommatia 8 kombwn kai ya xwrizei
        sched_loop(tid, B->nf, SCHED_DYNAMIC, 8, b3a_passA, B);
        barrier_wait(&P.bar);
        //upologismos kainwn
        sched_loop(tid, B->nf, SCHED_STATIC, 1, b3a_cs, B);
        barrier_wait(&P.bar);
        //an mikros arithmos kombwn seiriaka inclusive prefix sum
        if (B->nf < 16384) { if (tid == 0) { int32_t f; for (f = 1; f < B->nf; ++f) B->cs[f] += B->cs[f - 1]; } }
        else scan_spmd(tid, B->cs, B->nf, B->soff);//alliws parallhla
        barrier_wait(&P.bar);
        //seiriakh enhmerwsh h stamata h desmeuse neo xwro
        if (tid == 0) {
            B->total = B->nf > 0 ? B->cs[B->nf - 1] : 0;
            if (B->total == 0) B->stop = 1;
            else { qt_reserve_nodes(Tr, Tr->n_nodes + (int32_t)B->total); B->base = Tr->n_nodes; }
        }
        barrier_wait(&P.bar);
        if (B->stop) break;
        //dhmiourghse paidia
        sched_loop(tid, B->nf, SCHED_STATIC, 1, b3a_passB, B);
        barrier_wait(&P.bar);
        if (tid == 0) {
            int32_t nb2 = 0, kk;
            for (kk = 0; kk < B->nbig; ++kk) {
                const QTNode *nd = &Tr->node[B->biglist[kk]];
                int q;
                for (q = 0; q < 4; ++q) {
                    const int32_t c = nd->child[q];
                    //an to paidi uparxei den einai fullo kai exei polla shmeia biglist2
                    if (c != QT_NONE && !Tr->node[c].is_leaf && Tr->node[c].point_count > B->big) B->biglist2[nb2++] = c;
                }
            }
            //swap deiktes biglist kai biglist2 kai enhmerwnei plhthos megalwn kombwn
            { int32_t *tmp = B->biglist; B->biglist = B->biglist2; B->biglist2 = tmp; B->nbig = nb2; }
            //enhmerwsh dentrou
            Tr->n_nodes += (int32_t)B->total;
            Tr->n_levels = B->L + 2;
            Tr->level_start[B->L + 2] = Tr->n_nodes;
            B->L++;
            b3a_level_setup(B);
        }
        barrier_wait(&P.bar);
    }
    //kathe nhma enhmerwsh new_points
    sched_loop(tid, n, SCHED_STATIC, 1, b3a_fin, B);                         /* new_points[] and ys[] */
}
//ftiakse to dentro
void step3a_build_tree(const Embedding *Y, const Params *prm, AdaptiveQuadtree *Tr, PhaseTimers *T) {
    const vid_t n = Y->n;
    B3a B;
    size_t bigcap;
    (void)prm;
    ensure_pool();
    memset(&B, 0, sizeof B);
    B.Y = Y; B.Tr = Tr; B.big = g_big;
    bigcap = (size_t)n / (size_t)g_big + 8;

    TIMER_START(bld);
    B.cnt = (int32_t *)xmalloc(4 * (size_t)n * sizeof(int32_t));
    B.cs = (eid_t *)xmalloc(((size_t)n + 1) * sizeof(eid_t));
    B.biglist = (int32_t *)xmalloc(bigcap * sizeof(int32_t));
    B.biglist2 = (int32_t *)xmalloc(bigcap * sizeof(int32_t));
    B.hist = (int32_t *)xmalloc((size_t)P.nt * 16 * sizeof(int32_t));
    B.soff = (eid_t *)xcalloc(((size_t)P.nt + 1) * sizeof(eid_t));
    B.mm = (real_t *)xmalloc((size_t)P.nt * 8 * sizeof(real_t));
    pool_run(build_job, &B);
    Tr->level_start[Tr->n_levels] = Tr->n_nodes;
    xfree(B.cnt); xfree(B.cs); xfree(B.biglist); xfree(B.biglist2); xfree(B.hist); xfree(B.soff); xfree(B.mm);
    T->qt_levels = Tr->n_levels;
    TIMER_STOP(T, PH_QT_BUILD, bld);
}

////////////////////////////////////////////STEP 3B
//bres kentra mazas tou quadtree
static void com_job(int tid, void *arg) {
    AdaptiveQuadtree *Tr = (AdaptiveQuadtree *)arg;
    const int nt = P.nt;
    int L;
    //apo riza se gonio giati baros eksartatai apo paidi
    for (L = Tr->n_levels - 1; L >= 0; --L) {
        const int32_t lo = Tr->level_start[L], c = Tr->level_start[L + 1] - lo;
        const int32_t a = lo + (int32_t)((int64_t)c * tid / nt), b = lo + (int32_t)((int64_t)c * (tid + 1) / nt);
        int32_t id;
        for (id = a; id < b; ++id) qt_com_node(Tr, id);
        barrier_wait(&P.bar);
    }
}
//metra xrono kai upologise parallhla kentro mazas
void step3b_centers_of_mass(AdaptiveQuadtree *Tr, PhaseTimers *T) {
    TIMER_START(com);
    pool_run(com_job, Tr);
    TIMER_STOP(T, PH_QT_COM, com);
}

//////////////////////////////////////STEP 3C
typedef struct { const AdaptiveQuadtree *Tr; real_t th2; real_t *rep, *zp; long long *nv, *nl; } WalkCtx;
//Barnes–Hut se range lo-hi
static void walk_range(void *c, int tid, eid_t lo, eid_t hi) {
    WalkCtx *w = (WalkCtx *)c; eid_t s;
    for (s = lo; s < hi; ++s) {
        const size_t i = (size_t)w->Tr->old_points[s];
        //trekse algorithmo Barnes–Hut gia shmeio s
        bh_walk_slot(w->Tr, (vid_t)s, w->th2, &w->rep[2 * i], &w->rep[2 * i + 1], &w->zp[i], &w->nv[tid * 8], &w->nl[tid * 8]);
    }
}
//parallhlos suntonismos Barnes–Hut
void step3c_bh_walk(const AdaptiveQuadtree *Tr, const Params *prm, real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T) {
    WalkCtx w; int t;
    long long nv = 0, nl = 0;
    ensure_pool();
    w.Tr = Tr; w.th2 = prm->th * prm->th; w.rep = rep_raw; w.zp = z_part;
    w.nv = (long long *)calloc((size_t)P.nt * 8, sizeof(long long));
    w.nl = (long long *)calloc((size_t)P.nt * 8, sizeof(long long));
    TIMER_START(walk);
    parallel_for(Tr->n, g_sched, g_chunk_pts, walk_range, &w);
    *Z = z_reduce_pt(z_part, Tr->n);
    //sunolo kathe nhmatos
    for (t = 0; t < P.nt; ++t) { nv += w.nv[t * 8]; nl += w.nl[t * 8]; }
    T->bh_nodes_visited = nv; T->bh_leaf_pairs = nl;
    TIMER_STOP(T, PH_BH_WALK, walk);
    free(w.nv); free(w.nl);
}

//////////////////////////////////////////////STEP 4
typedef struct { 
    const real_t *fa, *rr;//aktatergastes dunameis kai apwstikes dunameis 
    real_t Z; //paragonta kanonikopoihshs
    real_t *fr, *g; //apwstikes dunameis kai gradient
    eid_t N; //plhthos suntetagmenwn
} S4;
#define S4_CH 8192
//grad_range gia kathe nhma gia diasthma lo-hi
static void s4_range(void *c, int tid, eid_t lo, eid_t hi) {
    S4 *x = (S4 *)c; eid_t k; (void)tid;
    for (k = lo; k < hi; ++k) {
        const eid_t a = k * S4_CH, b = (a + S4_CH < x->N) ? a + S4_CH : x->N;
        grad_range(x->fa, x->rr, x->Z, a, b, x->fr, x->g);
    }
}
//parallhlos upologismos gradient
void step4_gradient(const real_t *f_attr, const real_t *rep_raw, real_t Z, vid_t n, real_t *f_rep, real_t *grad, PhaseTimers *T) {
    S4 s; s.fa = f_attr; s.rr = rep_raw; s.Z = Z; s.fr = f_rep; s.g = grad; s.N = 2 * (eid_t)n;
    TIMER_START(grd);
    parallel_for((s.N + S4_CH - 1) / S4_CH, SCHED_STATIC, 1, s4_range, &s);
    TIMER_STOP(T, PH_GRAD, grd);
}
///////////////////////////////////////////O(n^2) lush
typedef struct { const Embedding *Y; real_t *rep, *zp; } DCtx;
static void dir_range(void *c, int tid, eid_t lo, eid_t hi) {
    DCtx *d = (DCtx *)c; eid_t i; (void)tid;
    for (i = lo; i < hi; ++i) direct_point(d->Y->xy, d->Y->n, (vid_t)i, &d->rep[2 * (size_t)i], &d->rep[2 * (size_t)i + 1], &d->zp[i]);
}

void direct_repulsion(const Embedding *Y, real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T) {
    DCtx d; d.Y = Y; d.rep = rep_raw; d.zp = z_part;
    TIMER_START(dir);
    parallel_for(Y->n, SCHED_STATIC, 1, dir_range, &d);
    *Z = z_reduce_pt(z_part, Y->n);
    TIMER_STOP(T, PH_DIRECT_REP, dir);
}