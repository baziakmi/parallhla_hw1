#ifndef TSNE_QUADTREE_H
#define TSNE_QUADTREE_H
#include "types.h"

#define QT_NONE (-1) //an den exei paidia

//ola mazi 64 bytes
typedef struct {
    real_t  node_x, node_y; 
    real_t  size2;           //mhkos pleuras ^ 2
    vid_t   qt_start;           //deikths 
    vid_t   point_count;    //arithmos shmeiwn kombou
    int32_t child[4];        //paidia node
    uint8_t level;           //epipedo node sto dentro
    uint8_t is_leaf;         //1 an xwris paidia, 0 an paidia
    char    filler[14];         //gia na einai sunolika 64 bytes
} QTNode;

//elegxos metaglothshs an to megethos den einnai 64bytes
typedef char qtnode_size_must_be_64[(sizeof(QTNode) == 64) ? 1 : -1];

//gewmetrikes plhrofories tou tetragwnou
typedef struct { real_t cx, cy, half; } QTGeom;   

typedef struct {
    vid_t   n;
    int     max_depth;
    real_t  root_cx, root_cy, root_half;  
    
    //omadopoioume shmeua pou anhkoun sto idio tetragwno
    vid_t  *old_points;      //arxiko ID shmeiou
    vid_t  *new_points;      //nea thesh shmeiou
    real_t *ys;        //omadopoihmena x kai y
    vid_t  *scratch;   //bohthhtikos pinakas

    QTNode *node;      //pinakas nodes se seira
    QTGeom *geom;      //gewmetria node
    int32_t n_nodes, cap_nodes;//arithmis kai mnhmh nodes

    int32_t *level_start;   //pinakas arxhs kathe epipedou
    int      n_levels; //arithmos dentrwn
} AdaptiveQuadtree;

//arxikopoihsh
void qt_init(AdaptiveQuadtree *T, vid_t n, int max_depth); 
//aukshsh xwrhthkothtas opote xreiazetai
void qt_reserve_nodes(AdaptiveQuadtree *T, int32_t need);
void qt_free(AdaptiveQuadtree *T);

#endif