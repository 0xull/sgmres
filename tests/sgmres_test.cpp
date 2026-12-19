#include "sgmres/sgmres.hpp"

#include <cstdint>

#include "check.hpp"
#include "sgmres/gmres.hpp"
#include "sgmres/krylov_basis.hpp"
#include "sgmres/problems.hpp"
#include "sgmres/sketch.hpp"
#include "sgmres/sketched_lstsq.hpp"

namespace {

// the sketch the solver draws in its first cycle.
sgmres::SketchMatrix first_sketch(sgmres::Index d, sgmres::Index n, std::uint64_t seed) {
  return sgmres::sparse_map(sgmres::sketch_rows(d), n, sgmres::sketch_nonzeros(d), seed);
}

// a cycle grown one column at a time has to land on what Algorithm 1.1 gets when it builds the
// whole basis first and factors S A B once at the end.
void matches_the_batch_algorithm() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(30, 0.5, 1.0);
  const sgmres::Vector f = sgmres::random_normal(a.rows(), 21);
  const sgmres::Index d = 10;

  const auto result = sgmres::sgmres(a, f, sgmres::Vector::Zero(a.rows()),
                                     {.max_basis = d, .max_cycles = 1, .tol = 1e-14, .seed = 5});
  CHECK(result.iterations == d);
  CHECK(static_cast<sgmres::Index>(result.history.size()) == d);

  const auto basis = sgmres::truncated_arnoldi(a, f, d, 2);
  const auto batch = sgmres::sketched_lstsq(first_sketch(d, a.rows(), 5), basis.ab, f);
  const sgmres::Vector x = basis.b * batch.y;
  CHECK((result.x - x).norm() <= 1e-12 * x.norm());
  CHECK_NEAR(result.history.back() * f.norm(), batch.residual_estimate, 1e-12 * f.norm());

  // Each new column projects S r onto a bigger space, so within a cycle the estimate never grows.
  for (std::size_t i = 1; i < result.history.size(); ++i) {
    CHECK(result.history[i] <= result.history[i - 1] * (1 + 1e-12));
  }
}

// sGMRES searches the same Krylov space as GMRES, so one cycle of GMRES(d) is the best it can do.
// (3.5) and (3.6) say how far off it can be, given the eps of each draw.
void close_to_gmres() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(30, 0.5, 1.0);
  const sgmres::Vector f = sgmres::random_normal(a.rows(), 21);
  const sgmres::Vector x0 = sgmres::Vector::Zero(a.rows());
  const sgmres::Index d = 10;

  const auto best = sgmres::gmres(a, f, x0, {.restart = d, .max_cycles = 1, .tol = 1e-14});
  const auto basis = sgmres::truncated_arnoldi(a, f, d, 2);
  sgmres::Matrix v(a.rows(), d + 1);
  v << basis.ab, f;

  for (std::uint64_t seed = 1; seed <= 8; ++seed) {
    const auto result =
        sgmres::sgmres(a, f, x0, {.max_basis = d, .max_cycles = 1, .tol = 1e-14, .seed = seed});
    const double eps = sgmres::distortion(first_sketch(d, a.rows(), seed), v);
    const double residual = result.relative_residual;

    CHECK(residual >= best.relative_residual * (1 - 1e-10));
    CHECK(residual <= (1 + eps) / (1 - eps) * best.relative_residual);
    CHECK(result.history.back() >= (1 - eps) * residual);
    CHECK(result.history.back() <= (1 + eps) * residual);
  }
}

// line 10. the cycle stops at the first column that would push kappa_2(T) past the limit and
// solves with the columns before it, as the batch algorithm would with that many.
void condition_limit() {
  // without the shift this problem is indefinite and its Krylov bases degrade quickly.
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(30, 0.5);
  const sgmres::Vector f = sgmres::random_normal(a.rows(), 3);
  const sgmres::Index d = 100;

  const auto result = sgmres::sgmres(
      a, f, sgmres::Vector::Zero(a.rows()),
      {.max_basis = d, .max_cycles = 1, .tol = 1e-14, .max_condition = 1e6, .seed = 7});
  const sgmres::Index kept = result.iterations - 1;  // the last column built is the one dropped
  CHECK(kept > 0 && kept < d - 1);

  const auto basis = sgmres::truncated_arnoldi(a, f, kept, 2);
  const auto batch = sgmres::sketched_lstsq(first_sketch(d, a.rows(), 7), basis.ab, f);
  CHECK(batch.condition <= 1e6);
  const sgmres::Vector x = basis.b * batch.y;
  CHECK((result.x - x).norm() <= 1e-8 * x.norm());
}

// a small basis forces restarts, which have to carry the solution all the way down to tol.
void restarted() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(16, 0.5, 1.0);
  const sgmres::Vector f = sgmres::random_normal(a.rows(), 11);

  const auto result = sgmres::sgmres(a, f, sgmres::Vector::Zero(a.rows()),
                                     {.max_basis = 10, .max_cycles = 100, .tol = 1e-10});
  CHECK(result.converged);
  CHECK(result.cycles > 1);
  CHECK((f - a * result.x).norm() <= 1e-10 * f.norm());
  CHECK(static_cast<sgmres::Index>(result.history.size()) == result.iterations);
}

// a cycle ends as soon as the estimate meets tol, long before max_basis.
void stops_early() {
  const sgmres::SparseMatrix a = sgmres::laplacian_2d(30);
  const sgmres::Vector f = sgmres::random_normal(a.rows(), 4);

  const auto result = sgmres::sgmres(a, f, sgmres::Vector::Zero(a.rows()), {.max_basis = 200});
  CHECK(result.converged);
  CHECK(result.iterations < 200);
}

void starts_converged() {
  const sgmres::SparseMatrix a = sgmres::convection_diffusion_2d(8, 0.5, 1.0);
  const sgmres::Vector x = sgmres::random_normal(a.rows(), 2);
  const sgmres::Vector f = a * x;

  const auto result = sgmres::sgmres(a, f, x);
  CHECK(result.converged);
  CHECK(result.iterations == 0);
}

}  // namespace

int main() {
  matches_the_batch_algorithm();
  close_to_gmres();
  condition_limit();
  restarted();
  stops_early();
  starts_converged();
  return sgmres::test::finish();
}
