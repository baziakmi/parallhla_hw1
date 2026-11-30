#ifndef TSNE_KERNELS_EXT_H
#define TSNE_KERNELS_EXT_H
#include "kernels.h"

//seirizetai eidikes periptwseis pou dinontai omoiomorfh katanomh
//dld me grammes me ligous geitones (katw apo 10) moirazei iso kommati se olous
//grafhmata me isa/xwris barh
static inline int perplexity_row_ref(const real_t *restrict w, vid_t deg, const Params *prm,
                                     real_t *restrict p, real_t *restrict beta_out) {
    
    real_t dmin, dmax;
    vid_t j;
    if (deg <= 0) { *beta_out = 0.0; return 1; }
    dmin = dmax = prm->w_is_sqdist ? w[0] : w[0] * w[0];
    for (j = 1; j < deg; ++j) {
        const real_t d = prm->w_is_sqdist ? w[j] : w[j] * w[j];
        if (d < dmin) dmin = d;
        if (d > dmax) dmax = d;
    }
    if ((real_t)deg <= prm->u || dmax == dmin) {
        const real_t uni = 1.0 / (real_t)deg;
        for (j = 0; j < deg; ++j) p[j] = uni;
        *beta_out = 0.0;
        return 0;
    }
    return perplexity_row(w, deg, prm, p, beta_out);
}

#endif
