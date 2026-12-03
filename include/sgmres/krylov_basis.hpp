#pragma once

#include "sgmres/types.hpp"

namespace sgmres {

    // A basis B of the Krylov space K_d(A, r), together with A * B. sGMRES needs A * B anyways, and it
    // falls out of building B for free.
    struct KrylovBasis {
        Matrix b; // n x d
        Matrix ab; // n x d, column j is A * b_j
    };

    // Arnoldi with each new vector orthogonalized only against the k before it (Algorithm 1.1, lines4
    // to 7). That costs O(n d k) instead of O(n d^2), and B is only orthonormal within each window of
    // k + 1 consecutive columns. k >= d - 1 gives full Arnoldi.
    // 
    // If A * b_j already lies in the span of that window, the space is invariant and the basis stops
    // short with fewer than d columns.
    KrylovBasis truncated_arnoldi(const SparseMatrix& a, const Vector& r, Index d, Index k);

    // one step of the above, for callers that grow the basis themselves. Columns 0 to j - 1 of b and ab
    // must be filled in. Builds b_j from A * b_{j-1} and fills in A * b_j, or returns false and leaves
    // column j alone when the space has turned out to be invariant.
    bool truncated_arnoldi_step(const SparseMatrix& a, Matrix& b, Matrix& ab, Index j, Index k);
    
} // namespace sgmres
