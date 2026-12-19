#include "sgmres/sketch.hpp"

#include <cmath>

#include "check.hpp"
#include "sgmres/linalg.hpp"
#include "sgmres/problems.hpp"

namespace {

void sizes() {
  CHECK(sgmres::sketch_rows(2) == 6);
  CHECK(sgmres::sketch_nonzeros(2) == 3);  // ceil(2 ln 3) = ceil(2.197), as in the talk
  CHECK(sgmres::sketch_rows(10) == 22);
  CHECK(sgmres::sketch_nonzeros(10) == 5);
  CHECK(sgmres::sketch_nonzeros(1) == 2);
}

// exactly zeta entries in every column, in distinct rows, each +-1/sqrt(zeta).
void structure() {
  const sgmres::Index s = 6;
  const sgmres::Index n = 1000;
  const sgmres::Index zeta = 3;
  const sgmres::SketchMatrix map = sgmres::sparse_map(s, n, zeta, 1);
  CHECK(map.rows() == s);
  CHECK(map.cols() == n);
  CHECK(map.nonZeros() == zeta * n);

  for (sgmres::Index col = 0; col < n; ++col) {
    sgmres::Index count = 0;
    for (sgmres::SketchMatrix::InnerIterator it(map, col); it; ++it) {
      CHECK_NEAR(std::abs(it.value()), 1.0 / std::sqrt(3.0), 1e-15);
      ++count;
    }
    CHECK(count == zeta);
  }
}

void seeds() {
  const sgmres::SketchMatrix a = sgmres::sparse_map(22, 500, 5, 7);
  const sgmres::SketchMatrix b = sgmres::sparse_map(22, 500, 5, 7);
  const sgmres::SketchMatrix c = sgmres::sparse_map(22, 500, 5, 8);
  CHECK((a - b).norm() == 0.0);
  CHECK((a - c).norm() > 0.0);
}

// on average S keeps squared length exactly. one draw can be well off, but the mean over 400 draws
// lands within a few percent of 1.
void preserves_length_on_average() {
  const sgmres::Vector v = sgmres::random_normal(2000, 3);
  double total = 0.0;
  for (std::uint64_t seed = 0; seed < 400; ++seed) {
    total += (sgmres::sparse_map(22, 2000, 5, seed) * v).squaredNorm() / v.squaredNorm();
  }
  CHECK_NEAR(total / 400.0, 1.0, 0.05);
}

// the talk's measurement: a 10-dimensional subspace of R^100000 through a 22-row sketch. theory
// says eps is around sqrt(10 / 22) = 0.67.
void embeds_a_subspace() {
  const sgmres::Index n = 100000;
  sgmres::Matrix v(n, 10);
  for (sgmres::Index j = 0; j < 10; ++j) v.col(j) = sgmres::random_normal(n, 100 + j);

  const double eps = sgmres::distortion(sgmres::sparse_map(22, n, 5, 2024), v);
  CHECK(eps > 0.3);
  CHECK(eps < 0.9);
}

// Section 2.3 on the raw Krylov basis r, A r, A^2 r, ..., which is badly conditioned. with
// S B = U T, kappa_2(T) is within a factor (1 + eps) / (1 - eps) of kappa_2(B) either way, which
// is why line 10 can watch the small T instead of the tall A B. And B T^{-1} is well conditioned
// whatever B was.
void whitening() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(30, 0.5, 1.0);
  const sgmres::Index d = 8;
  sgmres::Matrix b(a.rows(), d);
  b.col(0) = sgmres::random_normal(a.rows(), 8).normalized();
  for (sgmres::Index j = 1; j < d; ++j) {
    b.col(j) = a * b.col(j - 1);
    b.col(j).normalize();
  }

  const sgmres::SketchMatrix s =
      sgmres::sparse_map(sgmres::sketch_rows(d), a.rows(), sgmres::sketch_nonzeros(d), 11);
  const double eps = sgmres::distortion(s, b);
  const double factor = (1 + eps) / (1 - eps);

  const Eigen::HouseholderQR<sgmres::Matrix> qr(s * b);
  const double kappa_t =
      sgmres::condition_number(qr.matrixQR().topLeftCorner(d, d).triangularView<Eigen::Upper>());
  const double kappa_b = sgmres::condition_number(b);
  CHECK(kappa_b > 1e4);
  CHECK(kappa_b <= factor * kappa_t);
  CHECK(kappa_t <= factor * kappa_b);

  CHECK(sgmres::condition_number(sgmres::whiten(s, b)) <= factor);
}

}  // namespace

int main() {
  sizes();
  structure();
  seeds();
  preserves_length_on_average();
  embeds_a_subspace();
  whitening();
  return sgmres::test::finish();
}
