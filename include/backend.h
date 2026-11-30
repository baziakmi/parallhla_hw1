#ifndef TSNE_BACKEND_H
#define TSNE_BACKEND_H
#include "types.h"
#include "csr.h"
#include "quadtree.h"
#include "timers.h"

typedef struct {
    real_t   *beta;      //to bi gia kathe shmeia
    CSRMatrix P;         //pinakas pithanothtwn se CSR
    real_t   *F_attr;    
    real_t   *rep_raw;   
    real_t   *z_part;    
    real_t   *F_rep;     
    real_t    Z;         //paragontas kanonikopoihshs
    real_t   *grad;      //klhsh enhmerwshs shmeiwn
} TsneOutputs;

const char *backend_name(void);
//arxikopoihsh pereibalontos
void backend_init(int nthreads);
void backend_shutdown(void);

//PIPELINE STEPS
void step1_compute_P(const CSRMatrix *W, const Params *prm,
                     real_t *beta, CSRMatrix *P, PhaseTimers *T);
void step2_attraction(const CSRMatrix *P, const Embedding *Y,
                      real_t *f_attr, PhaseTimers *T);
void step3a_build_tree(const Embedding *Y, const Params *prm,
                       AdaptiveQuadtree *Tr, PhaseTimers *T);
void step3b_centers_of_mass(AdaptiveQuadtree *Tr, PhaseTimers *T);
void step3c_bh_walk(const AdaptiveQuadtree *Tr, const Params *prm,
                    real_t *rep_raw, real_t *z_part, real_t *Z, PhaseTimers *T);
void step4_gradient(const real_t *f_attr, const real_t *rep_raw, real_t Z,
                    vid_t n, real_t *f_rep, real_t *grad, PhaseTimers *T);
void direct_repulsion(const Embedding *Y, real_t *rep_raw, real_t *z_part,
                      real_t *Z, PhaseTimers *T);

#endif