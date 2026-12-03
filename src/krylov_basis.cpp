#include "sgmres/krylov_basis.hpp"

#include <algorithm>
#include <cassert>
#include <limits>

namespace sgmres {

KrylovBasis truncated_arnoldi(const SparseMatrix& a, const Vector& r, Index d, Index k) {
  assert(d > 0 && k > 0 && r.norm() > 0.0);
  const Index n = a.rows();

  KrylovBasis basis{Matrix(n, d), Matrix(n, d)};
  basis.b.col(0) = r / r.norm();
  basis.ab.col(0) = a * basis.b.col(0);

  for (Index j = 1; j < d; ++j) {
    if (!truncated_arnoldi_step(a, basis.b, basis.ab, j, k)) {
      basis.b.conservativeResize(n, j);
      basis.ab.conservativeResize(n, j);
      break;
    }
  }
  return basis;
}

bool truncated_arnoldi_step(const SparseMatrix& a, Matrix& b, Matrix& ab, Index j, Index k) {
  assert(j > 0 && k > 0 && b.cols() > j && ab.cols() > j);
  Vector w = ab.col(j - 1);
  const double scale = w.norm();

  // the last k columns are orthonormal among themselves, so one Gram-Schmidt sweep removes them.
  // it runs twice for the same reason as in arnoldi_step.
  const Index first = std::max<Index>(0, j - k);
  const auto window = b.middleCols(first, j - first);
  Vector coeffs = window.transpose() * w;
  w.noalias() -= window * coeffs;
  coeffs = window.transpose() * w;
  w.noalias() -= window * coeffs;

  const double norm = w.norm();
  if (norm <= 10 * std::numeric_limits<double>::epsilon() * scale) return false;

  b.col(j) = w / norm;
  ab.col(j) = a * b.col(j);
  return true;
}

}  // namespace sgmres