#ifndef TSNE_TIMERS_H
#define TSNE_TIMERS_H
#include <time.h>          /* clock_gettime needs -D_POSIX_C_SOURCE=200809L (set in Makefile) */

typedef enum {
    PH_P_BISECT = 0,  /* Step 1a: beta bisection + p_{j|i}   */
    PH_P_SYMM,        /* Step 1b: transpose + symmetrize     */
    PH_ATTR,          /* Step 2                               */
    PH_QT_BUILD,      /* Step 3a                              */
    PH_QT_COM,        /* Step 3b                              */
    PH_BH_WALK,       /* Step 3c (+ Z reduction)              */
    PH_GRAD,          /* Step 4                               */
    PH_DIRECT_REP,    /* O(n^2) validation / crossover        */
    PH_COUNT
} Phase;

typedef struct {
    double sec[PH_COUNT];            /* wall time, last repetition */
    double best[PH_COUNT];           /* min over repetitions       */
    long long bh_nodes_visited;      /* work metrics for crossover analysis */
    long long bh_leaf_pairs;
    int       qt_levels;
    int       bisect_unconverged;    /* rows that hit max_iter or the A2 clamp */
} PhaseTimers;

static inline double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
#define TIMER_START(tag)        double tmr_t0_##tag = now_sec()
#define TIMER_STOP(T, ph, tag)  ((T)->sec[ph] = now_sec() - tmr_t0_##tag)

#endif