#ifndef TSNE_TYPES_H    //apotroph diplou inclusion sto compilling
#define TSNE_TYPES_H
#include <stdint.h>
#include <stddef.h>

typedef int32_t vid_t;    //arithmhsh kombwn kai sthllwn
typedef int64_t eid_t;    //deiktes twn akmwn
typedef double  real_t;   //gia apofhgh rounding errors exoume double

#define CACHELINE 64

//struct parametrwn
typedef struct {
    real_t u;   //perplexity
    real_t th;  //theta
    real_t bisect_tol;       //tolerence dixotomishs
    int    bisect_max_iter;  //megisto epanalhpshs
    int    tree_max_depth;     //megisto bathos dentrou
    int    nthreads;         //number of threads
    int    chunk_rows;       //paketo ergasias
    int    chunk_pts;        //paketo ergasias
    int    w_is_sqdist;      //an oi apostaseis einai tetragwnikes
    int    sched_kind;       /* OpenMP loop schedule for irregular loops: 0=static 1=dynamic 2=guided */
    int    qt_big_node;      /* nodes with more points than this are partitioned by the whole team */
} Params;

typedef struct {             
    vid_t   n;                 //arithmis shmeiwn
    real_t *xy;              //monodiastatos pinakas 2*n se morfh [x0, y0, x1, y1, x2, y2, ...]
    //enas pinakas gia apofugei caache miss
} Embedding;

#endif