#ifndef TSNE_MEM_H  //apotroph diplou inclusion sto compilling
#define TSNE_MEM_H

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "types.h"

/*
https://www.geeksforgeeks.org/c/inline-function-in-c/
a function declared with the inline keyword
that suggests the compiler replace the function call 
with the actual function code
*/

//desmeush euthigramismenhs mnhmhs
static inline void *xmalloc(size_t mem_size_bytes) {
    size_t extra = (size_t)CACHELINE + sizeof(void *);
    void *raw = malloc(mem_size_bytes + extra);
    uintptr_t p;
    if (!raw) { fprintf(stderr, "out of memory (%zu mem_size_bytes)\n", mem_size_bytes); abort(); }
    //thelw ptr pollaplasio tou 64 dld tou cacheline
    p = ((uintptr_t)raw + sizeof(void *) + (CACHELINE - 1)) & ~(uintptr_t)(CACHELINE - 1);
    ((void **)p)[-1] = raw;           //apothhkeush arxikou pointer
    return (void *)p;
}

static inline void *xcalloc(size_t mem_size_bytes)
{
    void *p = xmalloc(mem_size_bytes);
    memset(p, 0, mem_size_bytes);    //mhdenismos desmeumenhs mnhmhs
    return p;
}


static inline void xfree(void *p) { if (p) free(((void **)p)[-1]); }

#endif