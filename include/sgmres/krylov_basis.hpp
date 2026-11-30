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
    
} // namespace sgmres
