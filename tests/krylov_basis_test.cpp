#include "sgmres/krylov_basis.hpp"

#include <algorithm>
#include <cmath>

#include "check.hpp"
#include "sgmres/problems.hpp"

namespace {

// d = 2 on the 8 x 8 example from the talk, where truncation changes nothing.
void hand_example() {
  const sgmres::SparseMatrix a = sgmres::tridiagonal(8, -1.0, 3.0, 1.0);
  const auto basis = sgmres::truncated_arnoldi(a, sgmres::Vector::Ones(8), 2, 2);
  CHECK(basis.b.cols() == 2);

  CHECK((basis.b.col(0) - sgmres::Vector::Constant(8, 1.0 / std::sqrt(8.0))).norm() < 1e-14);

  sgmres::Vector b2 = sgmres::Vector::Zero(8);
  b2[0] = 1.0 / std::sqrt(2.0);
  b2[7] = -1.0 / std::sqrt(2.0);
  CHECK((basis.b.col(1) - b2).norm() < 1e-14);

  // m_2 = A b_2 = (3, -1, 0, 0, 0, 0, -1, -3) / sqrt(2)
  CHECK_NEAR(basis.ab(0, 1), 3.0 / std::sqrt(2.0), 1e-14);
  CHECK_NEAR(basis.ab(7, 1), -3.0 / std::sqrt(2.0), 1e-14);
}

// Truncation changes the basis but not the space it spans.
void same_span_as_full_arnoldi() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(20, 0.5);
  const sgmres::Vector r = sgmres::random_normal(a.rows(), 4);
  const sgmres::Index d = 12;

  const sgmres::Matrix q = sgmres::truncated_arnoldi(a, r, d, d).b;
  CHECK((q.transpose() * q - sgmres::Matrix::Identity(d, d)).norm() < 1e-12);

  const sgmres::Matrix b = sgmres::truncated_arnoldi(a, r, d, 2).b;
  const sgmres::Matrix outside = b - q * (q.transpose() * b);
  CHECK(outside.norm() < 1e-12);
}

// Each column is orthogonal to the k before it, which is all truncation promises.
void local_orthogonality() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(20, 0.5);
  const sgmres::Index d = 20;
  const sgmres::Index k = 3;
  const auto basis = sgmres::truncated_arnoldi(a, sgmres::random_normal(a.rows(), 6), d, k);
  CHECK(basis.b.cols() == d);

  const sgmres::Matrix gram = basis.b.transpose() * basis.b;
  for (sgmres::Index j = 0; j < d; ++j) {
    CHECK_NEAR(gram(j, j), 1.0, 1e-14);
    for (sgmres::Index i = std::max<sgmres::Index>(0, j - k); i < j; ++i) {
      CHECK(std::abs(gram(i, j)) < 1e-14);
    }
  }
  CHECK((basis.ab - a * basis.b).norm() <= 1e-14 * basis.ab.norm());
}

// A = 2I keeps every vector where it is, so there is nothing to add after the first column.
void invariant_space() {
  const sgmres::SparseMatrix a = sgmres::tridiagonal(6, 0.0, 2.0, 0.0);
  const auto basis = sgmres::truncated_arnoldi(a, sgmres::random_normal(6, 5), 3, 2);
  CHECK(basis.b.cols() == 1);
  CHECK(basis.ab.cols() == 1);
}

}  // namespace

int main() {
  hand_example();
  same_span_as_full_arnoldi();
  local_orthogonality();
  invariant_space();
  return sgmres::test::finish();
}
