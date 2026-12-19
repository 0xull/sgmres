#include "sgmres/sketched_lstsq.hpp"

#include <cmath>
#include <cstdint>

#include "check.hpp"
#include "sgmres/krylov_basis.hpp"
#include "sgmres/problems.hpp"

namespace {

// the S drawn for the talk (slide 20), entries +-1/sqrt(3).
sgmres::SketchMatrix talk_sketch() {
  const int signs[6][8] = {{1, 1, 0, 0, 1, 1, 0, 0},  {0, -1, 0, 1, 0, 0, 1, 0},
                           {0, -1, 0, 0, 1, 0, 0, 0}, {0, 0, -1, -1, 1, -1, -1, -1},
                           {-1, 0, 1, 0, 0, 1, 0, 1}, {1, 0, -1, -1, 0, 0, 1, -1}};
  sgmres::Matrix dense(6, 8);
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 8; ++j) dense(i, j) = signs[i][j] / std::sqrt(3.0);
  }
  return dense.sparseView();
}

// slide 21: y = (0.91656, -0.16849), estimate 0.08922, true residual 0.15346.
void hand_example() {
  const sgmres::SparseMatrix a = sgmres::tridiagonal(8, -1.0, 3.0, 1.0);
  const sgmres::Vector f = sgmres::Vector::Ones(8);
  const auto basis = sgmres::truncated_arnoldi(a, f, 2, 2);

  const auto solution = sgmres::sketched_lstsq(talk_sketch(), basis.ab, f);
  CHECK_NEAR(solution.y[0], 0.91656, 1e-5);
  CHECK_NEAR(solution.y[1], -0.16849, 1e-5);
  CHECK_NEAR(solution.residual_estimate, 0.08922, 1e-5);
  CHECK_NEAR((f - basis.ab * solution.y).norm(), 0.15346, 1e-5);
  CHECK_NEAR(solution.condition, 1.3516, 1e-4);
}

// with S = I nothing is squashed, so the answer is the exact least-squares solution.
void identity_sketch() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(10, 0.5, 1.0);
  const sgmres::Vector r = sgmres::random_normal(a.rows(), 9);
  const auto basis = sgmres::truncated_arnoldi(a, r, 8, 2);

  sgmres::SketchMatrix identity(a.rows(), a.rows());
  identity.setIdentity();
  const auto solution = sgmres::sketched_lstsq(identity, basis.ab, r);
  const sgmres::Vector exact = basis.ab.colPivHouseholderQr().solve(r);
  CHECK((solution.y - exact).norm() <= 1e-12 * exact.norm());
  CHECK_NEAR(solution.residual_estimate, (r - basis.ab * exact).norm(), 1e-12 * r.norm());
}

// (3.5) and (3.6) on real draws, with eps measured for each S on V = range([AB, r]).
void guarantees() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(30, 0.5, 1.0);
  const sgmres::Vector r = sgmres::random_normal(a.rows(), 21);
  const sgmres::Index d = 10;
  const auto basis = sgmres::truncated_arnoldi(a, r, d, 2);
  const sgmres::Vector best_y = basis.ab.colPivHouseholderQr().solve(r);
  const double best = (r - basis.ab * best_y).norm();

  sgmres::Matrix v(a.rows(), d + 1);
  v << basis.ab, r;

  for (std::uint64_t seed = 1; seed <= 8; ++seed) {
    const sgmres::SketchMatrix s =
        sgmres::sparse_map(sgmres::sketch_rows(d), a.rows(), sgmres::sketch_nonzeros(d), seed);
    const double eps = sgmres::distortion(s, v);
    const auto solution = sgmres::sketched_lstsq(s, basis.ab, r);
    const double residual = (r - basis.ab * solution.y).norm();

    CHECK(eps < 1.0);
    CHECK(residual >= best * (1 - 1e-12));
    CHECK(residual <= (1 + eps) / (1 - eps) * best);
    CHECK(solution.residual_estimate >= (1 - eps) * residual);
    CHECK(solution.residual_estimate <= (1 + eps) * residual);
  }
}

}  // namespace

int main() {
  hand_example();
  identity_sketch();
  guarantees();
  return sgmres::test::finish();
}
