#ifndef TSNE_CSR_H  //apotroph diplou inclusion sto compilling
#define TSNE_CSR_H

#include "types.h"

/*
https://www.geeksforgeeks.org/dsa/sparse-matrix-representations-set-3-csr/
The CSR (Compressed Sparse Row) or the Yale Format is similar to the Array Representation of Sparse Matrix. 
We represent a matrix M (m * n), by three 1-D arrays or vectors called as A, IA, JA. 
Let NNZ denote the number of non-zero elements in M and note that 0-based indexing is used. 

    The A vector is of size NNZ and it stores the values of the non-zero elements of the matrix. The values appear in the order of traversing the matrix row-by-row
    The IA vector is of size m+1 stores the cumulative number of non-zero elements upto ( not including) the i-th row. It is defined by the recursive relation : 
        IA[0] = 0
        IA[i] = IA[i-1] + no of non-zero elements in the (i-1) th row of the Matrix
    The JA vector stores the column index of each element in the A vector. Thus it is of size NNZ as well.

To find the no of non-zero elements in say row i, we perform IA[i+1] - IA[i]. Notice how this representation 
is different to the array based implementation where the second vector stores the row indices of non-zero elements.
*/

typedef struct {
    vid_t   n_rows, n_cols; //grammes kai steiles pinaka
    eid_t   nnz;    //number of non zeroes
    eid_t  *row_ptr;   //pou teleiwnei kai pou ksekinaei kathe grammh, row_ptr[i] deixnei pou arxhzei h grammh i, to row_ptr[i + 1] pou teleiwnei
    vid_t  *col_idx;   //se poia sthlh anhkei kathe nnz
    real_t *val;       //Pij {pinakas pithanothtwn}
} CSRMatrix;

void csr_alloc(CSRMatrix *A, vid_t nr, vid_t nc, eid_t nnz);
void csr_free(CSRMatrix *A);
int  csr_validate(const CSRMatrix *A);                  /* sorted, in range, no dups; 0 = ok */
int  csr_read_mtx(const char *path, CSRMatrix *A);      /* expands symmetric storage, sorts rows */
void csr_row_degree_stats(const CSRMatrix *A, vid_t *min_d, vid_t *max_d, double *mean_d);

//upologismos antistrofou pinaka gia  P = (Pc + Pc^T) / (2n)
void csr_transpose_seq(const CSRMatrix *A, CSRMatrix *AT);

#endif