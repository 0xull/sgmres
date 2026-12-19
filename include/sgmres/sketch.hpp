#pragma once

#include <cstdint>

#include "sgmres/types.hpp"

namespace sgmres {

// column-major, unlike SparseMatrix. S is applied to the tall matrix A * B, and this way the
// product streams A * B one column at a time.
using SketchMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor>;

// sketch size for a basis of d vectors: s = 2(d + 1) rows (Algorithm 1.1, line 2) and
// zeta = ceil(2 ln(1 + d)) nonzeros per column (Section 2.3.2), never more than s.
Index sketch_rows(Index d);
Index sketch_nonzeros(Index d);

// sparse map, s x n. each column gets zeta nonzeros in distinct random rows, each +1/sqrt(zeta) or
// -1/sqrt(zeta) at random, so E|S v|^2 = |v|^2. applying it to an n x d matrix costs zeta * n * d.
SketchMatrix sparse_map(Index s, Index n, Index zeta, std::uint64_t seed);

// the smallest eps with (1 - eps)|v| <= |S v| <= (1 + eps)|v| for every v in the span of the
// columns of v_basis, read off the singular values of S Q for an orthonormal basis Q of that span.
// exact, but O(n p^2), so it is for checking the theory rather than for the solver.
double distortion(const SketchMatrix& s, const Matrix& v_basis);

// Whitening (Section 2.3). With S B = U T, the columns of B T^{-1} span the same space as B and
// kappa_2(B T^{-1}) <= (1 + eps) / (1 - eps), however badly conditioned B is, as long as it has
// full column rank. it costs O(n d^2), and Section 5.3 notes the basis soon degrades again
// afterwards, so the solver restarts instead.
Matrix whiten(const SketchMatrix& s, const Matrix& b);

}  // namespace sgmres
