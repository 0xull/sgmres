#pragma once

#include <cstdint>

#include "sgmres/solve_result.hpp"
#include "sgmres/types.hpp"

namespace sgmres {

struct SgmresOptions {
  Index max_basis = 200;  // d, the most basis vectors in one cycle. the sketch has 2(d + 1) rows.
  Index truncation = 2;   // k, see truncated_arnoldi
  Index max_cycles = 200;
  double tol = 1e-8;            // stop once ||f - A x|| <= tol * ||f||
  double max_condition = 1e15;  // line 10. Section 3.4: kappa_2(A B) <= 1e15 is safe in double.
  std::uint64_t seed = 1;       // cycle c draws its sketch with seed + c, so runs repeat exactly
};

// Sketched GMRES, Algorithm 1.1 grown one column at a time (Section 5.2) and restarted (Section
// 5.3). each cycle draws a new sparse map S and keeps a QR factorization of S A B up to date as B
// grows, which gives the residual estimate after every step. a cycle ends when the estimate meets
// tol, when B reaches max_basis, or when the triangular factor passes max_condition. in that last
// case the new column is dropped, and the next cycle starts from the solution built so far.
//
// only B is stored at full length, so the memory is about that of GMRES(max_basis) plus the
// sketch, which holds zeta * n nonzeros.
SolveResult sgmres(const SparseMatrix& a, const Vector& f, const Vector& x0,
                   const SgmresOptions& options = {});

}  // namespace sgmres
